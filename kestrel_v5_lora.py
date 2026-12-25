from collections import deque
import math
import os
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

os.system("")  # Smooth in-place animation in PowerShell

AGENT_NAME = "KESTREL-5A"
FORCES = [-55.0, -10.0, -2.0, 2.0, 10.0, 55.0]

# Worlds 0, 1, 2 are trained sequentially. World 3 (MARS) is NEVER trained!
WORLDS = [
    {"name": "MOON",    "g": 1.62,  "mc": 0.20, "mp": 0.04},
    {"name": "EARTH",   "g": 9.81,  "mc": 1.00, "mp": 0.10},
    {"name": "JUPITER", "g": 24.80, "mc": 5.00, "mp": 1.00},
    {"name": "MARS",    "g": 3.71,  "mc": 0.45, "mp": 0.06},  # Unseen zero-shot test
]

MAX_ANGLE = 0.2094
MAX_X = 2.4
MAX_STEPS = 200
HISTORY_LEN = 3
FLUSH_THRESH = 0.55
NOVELTY_THRESH = 0.45
NOVELTY_PATIENCE = 5
BLEND_TEMP = 0.15  # Soft routing temperature (sharp on known worlds, blends on Mars)


def slog(val):
    return math.copysign(math.log1p(abs(val)), val) / 4.0


def felt_mobility(force, obs_x_acc):
    raw = math.log((abs(obs_x_acc) + 0.5) / (abs(force) + 0.5)) / 2.0
    return max(-1.5, min(1.5, raw))


# 1. BLIND SHIFTING-GRAVITY PHYSICS ENGINE (ZERO PLANET LABELS)
class BlindGravityEnv:
    def __init__(self):
        self.length = 0.5
        self.tau = 0.02
        self.world_id = 0
        self.history = deque(maxlen=HISTORY_LEN)
        self.last_mob = None
        self.flush_steps = []
        self.reset(0)

    def shift_world(self, world_id):
        self.world_id = world_id
        cfg = WORLDS[world_id]
        self.g = cfg["g"]
        self.mc = cfg["mc"]
        self.mp = cfg["mp"]

    def reset(self, world_id, init_state=None):
        self.shift_world(world_id)
        if init_state is None:
            self.x = random.uniform(-1.0, 1.0)
            self.x_dot = random.uniform(-0.15, 0.15)
            self.theta = random.uniform(-0.05, 0.05)
            self.theta_dot = random.uniform(-0.05, 0.05)
        else:
            self.x, self.x_dot, self.theta, self.theta_dot = init_state

        self.steps = 0
        self.last_mob = None
        self.flush_steps = []
        self.history.clear()
        for _ in range(HISTORY_LEN):
            self.history.append((0.0, 0.0, 0.0, 0.0))
        return self._state()

    def _state(self):
        obs = [
            self.x / MAX_X,
            max(-2.0, min(2.0, self.x_dot / 3.0)),
            self.theta / MAX_ANGLE,
            max(-2.0, min(2.0, self.theta_dot / 2.5)),
        ]
        for f_s, xa_s, ta_s, mob in self.history:
            obs.extend((f_s, xa_s, ta_s, mob))
        return obs

    def step(self, action):
        force = FORCES[action]
        prev_x_dot = self.x_dot
        prev_theta_dot = self.theta_dot

        costheta = math.cos(self.theta)
        sintheta = math.sin(self.theta)
        total_mass = self.mc + self.mp
        polemass_length = self.mp * self.length

        temp = (force + polemass_length * (self.theta_dot ** 2) * sintheta) / total_mass
        thetaacc = (self.g * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.mp * (costheta ** 2) / total_mass)
        )
        xacc = temp - polemass_length * thetaacc * costheta / total_mass

        self.x += self.tau * self.x_dot
        self.x_dot += self.tau * xacc
        self.theta += self.tau * self.theta_dot
        self.theta_dot += self.tau * thetaacc
        self.steps += 1

        obs_x_acc = (self.x_dot - prev_x_dot) / self.tau
        obs_theta_acc = (self.theta_dot - prev_theta_dot) / self.tau
        mob = felt_mobility(force, obs_x_acc)
        reading = (slog(force), slog(obs_x_acc), slog(obs_theta_acc), mob)

        if self.last_mob is not None and abs(mob - self.last_mob) > FLUSH_THRESH:
            self.history.clear()
            for _ in range(HISTORY_LEN - 1):
                self.history.append((0.0, 0.0, 0.0, 0.0))
            self.history.append(reading)
            self.flush_steps.append(self.steps)
        else:
            self.history.append(reading)

        self.last_mob = mob

        failed = abs(self.x) > MAX_X or abs(self.theta) > MAX_ANGLE
        timeout = self.steps >= MAX_STEPS

        if failed:
            return self._state(), -5.0, True, False

        reward = 1.0 - 0.5 * abs(self.theta / MAX_ANGLE) - 0.35 * abs(self.x / MAX_X)
        return self._state(), reward, False, timeout


# 2. KESTREL-5A ARCHITECTURE: SHARED BASE TRUNK + RANK-4 LoRA EXPERTS
class BaseTrunk(nn.Module):
    """5,638-parameter shared backbone trained on World 0, then frozen permanently."""
    def __init__(self, obs_dim=16, hidden_dim=64, action_dim=len(FORCES)):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)


class EmptyAdapter(nn.Module):
    """Zero-parameter placeholder for Expert #0 (uses pure frozen BaseTrunk)."""
    is_lora = False


class LoRABlock(nn.Module):
    """Low-rank bypass delta_W = B @ A plus lightweight bias shift."""
    def __init__(self, in_dim, out_dim, rank=4):
        super().__init__()
        self.A = nn.Parameter(torch.randn(rank, in_dim) * 0.08)
        self.B = nn.Parameter(torch.zeros(out_dim, rank))
        self.db = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        return F.linear(F.linear(x, self.A), self.B) + self.db


class LoRAAdapter(nn.Module):
    """1,246-parameter rank-4 LoRA specialist (78% smaller than a full Kestrel-3 module)."""
    is_lora = True

    def __init__(self, obs_dim=16, hidden_dim=64, action_dim=len(FORCES), rank=4):
        super().__init__()
        self.b1 = LoRABlock(obs_dim, hidden_dim, rank)
        self.b2 = LoRABlock(hidden_dim, hidden_dim, rank)
        self.b3 = LoRABlock(hidden_dim, action_dim, rank)


class KestrelLoRABrain(nn.Module):
    def __init__(self, rank=4):
        super().__init__()
        self.rank = rank
        self.base_net = BaseTrunk()
        self.target_base = BaseTrunk()
        self.target_base.load_state_dict(self.base_net.state_dict())

        # Expert #0 is the base trunk itself (0 extra params); new regimes append LoRAAdapters
        self.adapters = nn.ModuleList([EmptyAdapter()])
        self.target_adapters = nn.ModuleList([EmptyAdapter()])

        self.centroids = [None]
        self.centroid_counts = [0]
        self.active_idx = 0
        self.novelty_streak = 0

    def param_count(self):
        base_p = sum(p.numel() for p in self.base_net.parameters())
        lora_p = sum(p.numel() for p in self.adapters.parameters())
        return base_p + lora_p

    def forward_expert(self, x, idx, use_target=False):
        trunk = self.target_base if use_target else self.base_net
        ad = self.target_adapters[idx] if use_target else self.adapters[idx]

        h1 = trunk.fc1(x)
        if ad.is_lora:
            h1 = h1 + ad.b1(x)
        h1 = F.relu(h1)

        h2 = trunk.fc2(h1)
        if ad.is_lora:
            h2 = h2 + ad.b2(h1)
        h2 = F.relu(h2)

        out = trunk.fc3(h2)
        if ad.is_lora:
            out = out + ad.b3(h2)
        return out

    def update_centroid(self, idx, mob):
        c = self.centroids[idx]
        n = self.centroid_counts[idx]
        self.centroids[idx] = mob if c is None else (c * n + mob) / (n + 1)
        self.centroid_counts[idx] = min(n + 1, 500)

    def soft_weights(self, mob, temperature=BLEND_TEMP):
        """Distance-weighted soft routing: sharp (>99%) on trained worlds, smooth blend on Mars."""
        n = len(self.adapters)
        if mob is None:
            return [1.0] + [0.0] * (n - 1)

        dists = [abs(mob - c) if c is not None else 99.0 for c in self.centroids]
        min_d = min(dists)
        exps = [math.exp(-(d - min_d) / temperature) for d in dists]
        total = sum(exps)
        return [e / total for e in exps]

    def check_neurogenesis(self, mob):
        if mob is None or self.centroids[self.active_idx] is None:
            return False

        min_dist = min(abs(mob - c) for c in self.centroids if c is not None)
        if min_dist > NOVELTY_THRESH:
            self.novelty_streak += 1
        else:
            self.novelty_streak = 0

        if self.novelty_streak >= NOVELTY_PATIENCE:
            old_params = self.param_count()

            # Freeze shared base trunk & sync target base permanently
            for p in self.base_net.parameters():
                p.requires_grad = False
            self.target_base.load_state_dict(self.base_net.state_dict())

            # Freeze all previously learned LoRA adapters
            for ad in self.adapters:
                for p in ad.parameters():
                    p.requires_grad = False

            # Spawn a tiny Rank-4 LoRA adapter instead of a full network
            new_ad = LoRAAdapter(rank=self.rank)
            new_tgt = LoRAAdapter(rank=self.rank)
            new_tgt.load_state_dict(new_ad.state_dict())
            self.adapters.append(new_ad)
            self.target_adapters.append(new_tgt)
            self.centroids.append(mob)
            self.centroid_counts.append(1)

            self.active_idx = len(self.adapters) - 1
            self.novelty_streak = 0
            added = self.param_count() - old_params
            print(
                f"  >>> [LoRA NEUROGENESIS] Novel physics felt (mob={mob:+.2f}, dist={min_dist:.2f}) "
                f"-> Spawned LoRA Adapter #{self.active_idx} (+{added:,} params)! "
                f"Total: {old_params:,} -> {self.param_count():,}"
            )
            return True
        return False

    def act(self, state, mob, force_expert=None):
        s_t = torch.tensor(state, dtype=torch.float32)
        with torch.no_grad():
            if force_expert is not None:
                q_vals = self.forward_expert(s_t, force_expert)
                weights = [1.0 if i == force_expert else 0.0 for i in range(len(self.adapters))]
                return int(torch.argmax(q_vals).item()), weights

            weights = self.soft_weights(mob)
            q_blend = None
            for i, w in enumerate(weights):
                if w > 1e-3:
                    q_i = self.forward_expert(s_t, i)
                    q_blend = w * q_i if q_blend is None else q_blend + w * q_i
            return int(torch.argmax(q_blend).item()), weights


# 3. FAIR EXAM (100% BLIND, ZERO LABELS)
EVAL_STARTS = [
    (-0.30,  0.00, -0.05,  0.00),
    ( 0.00,  0.00, -0.03,  0.05),
    ( 0.00,  0.00,  0.01, -0.02),
    ( 0.00,  0.00,  0.03, -0.05),
    ( 0.30,  0.00,  0.05,  0.00),
]


def evaluate(brain, env, world_id, force_expert=None):
    brain.eval()
    total_steps = 0
    for start in EVAL_STARTS:
        state = env.reset(world_id, init_state=start)
        for _ in range(MAX_STEPS):
            action, _ = brain.act(state, env.last_mob, force_expert=force_expert)
            state, _, failed, timeout = env.step(action)
            if failed or timeout:
                break
        total_steps += env.steps
    return total_steps / len(EVAL_STARTS)


# 4. TRAINING LOOP (BASE TRUNK ON WORLD 0 -> TINY LoRA ADAPTERS ON WORLDS 1+)
def make_active_optimizer(brain):
    if brain.active_idx == 0:
        return optim.Adam(brain.base_net.parameters(), lr=1.5e-3)
    return optim.Adam(brain.adapters[brain.active_idx].parameters(), lr=3.0e-3)


def train_world_lora(brain, env, world_id, max_episodes=460):
    buffer = []
    total_steps = 0
    train_ep = 0
    opt = make_active_optimizer(brain)

    for ep in range(max_episodes):
        state = env.reset(world_id)
        eps = max(0.05, 1.0 - train_ep / 180.0)
        done = False

        while not done:
            if random.random() < eps:
                action = random.randint(0, len(FORCES) - 1)
            else:
                with torch.no_grad():
                    q_vals = brain.forward_expert(torch.tensor(state, dtype=torch.float32), brain.active_idx)
                    action = int(torch.argmax(q_vals).item())

            next_state, reward, failed, timeout = env.step(action)
            done = failed or timeout

            if brain.check_neurogenesis(env.last_mob):
                buffer.clear()
                train_ep = 0
                opt = make_active_optimizer(brain)
            elif env.last_mob is not None and brain.novelty_streak == 0:
                brain.update_centroid(brain.active_idx, env.last_mob)

            if brain.novelty_streak == 0:
                buffer.append((state, action, reward, next_state, float(failed)))
                if len(buffer) > 10000:
                    buffer.pop(0)

            state = next_state
            total_steps += 1

            if len(buffer) >= 128 and total_steps % 2 == 0:
                idx = brain.active_idx
                brain.train()

                batch = random.sample(buffer, 32)
                s, a, r, ns, f = zip(*batch)

                s_t = torch.tensor(s, dtype=torch.float32)
                a_t = torch.tensor(a, dtype=torch.long).unsqueeze(1)
                r_t = torch.tensor(r, dtype=torch.float32)
                ns_t = torch.tensor(ns, dtype=torch.float32)
                f_t = torch.tensor(f, dtype=torch.float32)

                q_pred = brain.forward_expert(s_t, idx, use_target=False).gather(1, a_t).squeeze(1)
                with torch.no_grad():
                    q_next = brain.forward_expert(ns_t, idx, use_target=True).max(1).values
                    q_target = r_t + 0.95 * q_next * (1.0 - f_t)

                loss = F.smooth_l1_loss(q_pred, q_target)
                opt.zero_grad()
                loss.backward()
                active_mod = brain.base_net if idx == 0 else brain.adapters[idx]
                nn.utils.clip_grad_norm_(active_mod.parameters(), 5.0)
                opt.step()

                target_mod = brain.target_base if idx == 0 else brain.target_adapters[idx]
                with torch.no_grad():
                    for p, tp in zip(active_mod.parameters(), target_mod.parameters()):
                        tp.data.mul_(0.99).add_(p.data, alpha=0.01)

        train_ep += 1
        if train_ep >= 120 and train_ep % 20 == 0:
            if evaluate(brain, env, world_id) >= 198.0:
                return ep + 1

    return max_episodes


# 5. LIVE ASCII VIEWER (Displays Live LoRA Blend Weights!)
def render_pole_frame(env, last_force, weights, label):
    width = 41
    height = 6
    canvas = [[" " for _ in range(width)] for _ in range(height)]

    cart_col = int(round((env.x + MAX_X) / (2 * MAX_X) * (width - 5))) + 2
    cart_col = max(2, min(width - 3, cart_col))

    vis_angle = env.theta * 3.0
    pole_ch = "|" if abs(env.theta) < 0.025 else ("/" if env.theta > 0 else "\\")

    for seg in range(1, 6):
        px = int(round(cart_col + seg * math.sin(vis_angle) * 1.8))
        py = height - int(round(seg * math.cos(vis_angle)))
        if 0 <= px < width and 0 <= py < height:
            canvas[py][px] = "O" if seg == 5 else pole_ch

    track = ["="] * width
    for offset, ch in zip((-2, -1, 0, 1, 2), "[###]"):
        track[cart_col + offset] = ch

    deg = math.degrees(env.theta)
    w = WORLDS[env.world_id]
    w0 = int(round(weights[0] * 100)) if len(weights) > 0 else 0
    w1 = int(round(weights[1] * 100)) if len(weights) > 1 else 0
    w2 = int(round(weights[2] * 100)) if len(weights) > 2 else 0
    header = (
        f"{AGENT_NAME} {label} | {w['name']:<7} | Blend M:{w0:2d}% E:{w1:2d}% J:{w2:2d}% | "
        f"Step {env.steps:3d}/{MAX_STEPS} | {deg:+5.1f} deg | {last_force:+5.1f}N"
    ).ljust(96)

    lines = [header, "+" + "-" * width + "+"]
    for row in canvas:
        lines.append("|" + "".join(row) + "|")
    lines.append("|" + "".join(track) + "|")
    lines.append("+" + "-" * width + "+")
    return "\n".join(lines)


def watch_flight(brain, env, schedule, label, delay=0.05):
    brain.eval()
    shifts = dict(schedule)
    state = env.reset(shifts[0], init_state=(0.0, 0.0, 0.04, 0.0))
    init_w = [1.0] + [0.0] * (len(brain.adapters) - 1)
    print(render_pole_frame(env, 0.0, init_w, label), flush=True)
    time.sleep(delay)

    failed = False
    last_force = 0.0
    weights = init_w
    for step_i in range(MAX_STEPS):
        if step_i > 0 and step_i in shifts:
            env.shift_world(shifts[step_i])

        action, weights = brain.act(state, env.last_mob)
        last_force = FORCES[action]
        state, _, failed, timeout = env.step(action)

        if env.steps % 2 == 0 or failed or timeout:
            print("\033[10A" + render_pole_frame(env, last_force, weights, label), flush=True)
            time.sleep(delay)
        if failed or timeout:
            break

    route = " -> ".join(WORLDS[w]["name"] for _, w in schedule)
    if failed:
        print(f"--> {AGENT_NAME} CRASHED during {route} ({WORLDS[env.world_id]['name']}) at step {env.steps}/{MAX_STEPS}!\n")
    else:
        print(f"--> {AGENT_NAME} SURVIVED BLIND {route} for {MAX_STEPS}/{MAX_STEPS} steps!\n")


# ==============================================================================
# RUN KESTREL-5A: LoRA NEUROGENESIS (Moon -> Earth -> Jupiter) + ZERO-SHOT MARS
# ==============================================================================
random.seed(42)
torch.manual_seed(42)

env = BlindGravityEnv()
kestrel5 = KestrelLoRABrain(rank=4)

print(f"=== {AGENT_NAME} | LoRA NEUROGENESIS (Base Trunk: {kestrel5.param_count():,} params, Rank-4 LoRA: +1,246/world) ===")

scores = []
for w_id in range(3):
    eps_used = train_world_lora(kestrel5, env, w_id)
    row = [evaluate(kestrel5, env, i) for i in range(3)]
    scores.append(row)
    summary = " | ".join(f"{WORLDS[i]['name']}: {row[i]:5.1f}/200" for i in range(3))
    print(f"After {WORLDS[w_id]['name']:<7} ({eps_used:3d} eps, {kestrel5.param_count():,} params) -> {summary}")

avg = (sum(scores[2]) / 3.0) / MAX_STEPS * 100.0
bwt = (sum(scores[2][i] - scores[i][i] for i in range(2)) / 2.0) / MAX_STEPS * 100.0
print(f"\n{AGENT_NAME} Trained Worlds Avg: {avg:.1f}% | BWT: {bwt:+.1f}%")
print(f"Final Params: {kestrel5.param_count():,}  (Kestrel-3 was 16,914 -> {100.0 * (1 - kestrel5.param_count()/16914):.1f}% smaller!)")
print("Learned Felt-Mobility Centroids:", [round(c, 3) for c in kestrel5.centroids])

# ZERO-SHOT TRANSFER TEST: DROP KESTREL-5A ONTO UNSEEN MARS (g=3.71, mc=0.45)
print("\n=== ZERO-SHOT TRANSFER TEST: UNSEEN MARS (0 training episodes!) ===")
mars_m = evaluate(kestrel5, env, 3, force_expert=0)
mars_e = evaluate(kestrel5, env, 3, force_expert=1)
mars_j = evaluate(kestrel5, env, 3, force_expert=2)
mars_blend = evaluate(kestrel5, env, 3, force_expert=None)

# Inspect Mars felt mobility and live blend weights
s = env.reset(3, init_state=(0.0, 0.0, 0.04, 0.0))
a0, _ = kestrel5.act(s, env.last_mob)
env.step(a0)
mars_w = kestrel5.soft_weights(env.last_mob)

print(f"  Mars Felt Mobility: {env.last_mob:+.3f} -> Auto Blend: Moon {mars_w[0]*100:.0f}% | Earth {mars_w[1]*100:.0f}% | Jupiter {mars_w[2]*100:.0f}%")
print(f"  Moon-only expert on Mars:    {mars_m:5.1f}/200")
print(f"  Earth-only expert on Mars:   {mars_e:5.1f}/200")
print(f"  Jupiter-only expert on Mars: {mars_j:5.1f}/200")
print(f"  KESTREL-5A Soft LoRA Blend:  {mars_blend:5.1f}/200  (ZERO-SHOT!)\n")

torch.save(
    {
        "state_dict": kestrel5.state_dict(),
        "centroids": kestrel5.centroids,
        "num_adapters": len(kestrel5.adapters),
        "rank": kestrel5.rank,
    },
    "kestrel_v5_lora.pt",
)
print("Saved LoRA brain to kestrel_v5_lora.pt\n")

input(f"Press Enter to watch {AGENT_NAME} fly ZERO-SHOT MARS and a 4-PLANET SHIFT...")
print()

watch_flight(kestrel5, env, [(0, 3)], label="ZERO-SHOT")
watch_flight(kestrel5, env, [(0, 0), (50, 3), (100, 1), (150, 2)], label="4-PLANET ")