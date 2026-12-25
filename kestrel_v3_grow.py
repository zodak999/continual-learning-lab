from collections import deque
import math
import os
import random
import time
import torch
import torch.nn as nn
import torch.optim as optim

os.system("")  # Smooth in-place animation in PowerShell

AGENT_NAME = "KESTREL-3"
FORCES = [-55.0, -10.0, -2.0, 2.0, 10.0, 55.0]

WORLDS = [
    {"name": "MOON",    "g": 1.62,  "mc": 0.20, "mp": 0.04},
    {"name": "EARTH",   "g": 9.81,  "mc": 1.00, "mp": 0.10},
    {"name": "JUPITER", "g": 24.80, "mc": 5.00, "mp": 1.00},
]

MAX_ANGLE = 0.2094
MAX_X = 2.4
MAX_STEPS = 200
HISTORY_LEN = 3
FLUSH_THRESH = 0.55
NOVELTY_THRESH = 0.45   # Distance in felt_mobility that triggers neurogenesis
NOVELTY_PATIENCE = 5    # Consecutive novel frames required before growing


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


# 2. DYNAMICALLY EXPANDABLE KESTREL-3 ARCHITECTURE
class SpecialistModule(nn.Module):
    """5,574-parameter modular specialist spawned on demand."""
    def __init__(self, obs_dim=16, hidden_dim=64, action_dim=len(FORCES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class KestrelGrowingBrain(nn.Module):
    def __init__(self):
        super().__init__()
        self.modules_list = nn.ModuleList([SpecialistModule()])
        self.targets_list = nn.ModuleList([SpecialistModule()])
        self.targets_list[0].load_state_dict(self.modules_list[0].state_dict())

        # Proprioceptive centroid (felt_mobility) for each spawned specialist
        self.centroids = [None]
        self.centroid_counts = [0]
        self.active_idx = 0
        self.novelty_streak = 0

    def param_count(self):
        return sum(p.numel() for p in self.modules_list.parameters())

    def update_centroid(self, idx, mob):
        c = self.centroids[idx]
        n = self.centroid_counts[idx]
        self.centroids[idx] = mob if c is None else (c * n + mob) / (n + 1)
        self.centroid_counts[idx] = min(n + 1, 500)

    def route(self, mob):
        """100% blind routing: Step 0 uses Module 0 (safe probe); Step >=1 matches nearest centroid."""
        if mob is None:
            return 0
        best_idx = 0
        best_dist = float("inf")
        for i, c in enumerate(self.centroids):
            if c is None:
                continue
            d = abs(mob - c)
            if d < best_dist:
                best_dist = d
                best_idx = i
        return best_idx

    def check_neurogenesis(self, mob):
        """If felt physics is far from every known module, freeze old modules & grow a new one."""
        if mob is None or self.centroids[self.active_idx] is None:
            return False

        min_dist = min(abs(mob - c) for c in self.centroids if c is not None)
        if min_dist > NOVELTY_THRESH:
            self.novelty_streak += 1
        else:
            self.novelty_streak = 0

        if self.novelty_streak >= NOVELTY_PATIENCE:
            old_params = self.param_count()
            # Freeze all existing specialists permanently (structural zero forgetting)
            for mod in self.modules_list:
                for p in mod.parameters():
                    p.requires_grad = False

            # Spawn a brand-new specialist
            new_mod = SpecialistModule()
            new_tgt = SpecialistModule()
            new_tgt.load_state_dict(new_mod.state_dict())
            self.modules_list.append(new_mod)
            self.targets_list.append(new_tgt)
            self.centroids.append(mob)
            self.centroid_counts.append(1)
            self.active_idx = len(self.modules_list) - 1
            self.novelty_streak = 0

            print(
                f"  >>> [NEUROGENESIS] Novel physics felt (mob={mob:+.2f}, dist={min_dist:.2f}) "
                f"-> Spawned Specialist #{self.active_idx}! "
                f"Params: {old_params:,} -> {self.param_count():,}"
            )
            return True
        return False

    def act(self, state, mob):
        idx = self.route(mob)
        with torch.no_grad():
            q_vals = self.modules_list[idx](torch.tensor(state, dtype=torch.float32))
            return int(torch.argmax(q_vals).item()), idx


# 3. FAIR EXAM (100% BLIND, ZERO LABELS)
EVAL_STARTS = [
    (-0.30,  0.00, -0.05,  0.00),
    ( 0.00,  0.00, -0.03,  0.05),
    ( 0.00,  0.00,  0.01, -0.02),
    ( 0.00,  0.00,  0.03, -0.05),
    ( 0.30,  0.00,  0.05,  0.00),
]


def evaluate(brain, env, world_id):
    brain.eval()
    total_steps = 0
    for start in EVAL_STARTS:
        state = env.reset(world_id, init_state=start)
        for _ in range(MAX_STEPS):
            action, _ = brain.act(state, env.last_mob)
            state, _, failed, timeout = env.step(action)
            if failed or timeout:
                break
        total_steps += env.steps
    return total_steps / len(EVAL_STARTS)


# 4. CONTINUAL TRAINING LOOP (NO REPLAY BUFFER NEEDED!)
def train_world_growing(brain, env, world_id, max_episodes=420):
    buffer = []
    total_steps = 0
    opt = optim.Adam(brain.modules_list[brain.active_idx].parameters(), lr=1.5e-3)

    for ep in range(max_episodes):
        state = env.reset(world_id)
        eps = max(0.05, 1.0 - ep / 180.0)
        done = False

        while not done:
            if random.random() < eps:
                action = random.randint(0, len(FORCES) - 1)
            else:
                with torch.no_grad():
                    q_vals = brain.modules_list[brain.active_idx](torch.tensor(state, dtype=torch.float32))
                    action = int(torch.argmax(q_vals).item())

            next_state, reward, failed, timeout = env.step(action)
            done = failed or timeout

            # Check if the environment feels completely new -> grow a new specialist!
            if brain.check_neurogenesis(env.last_mob):
                buffer.clear()
                opt = optim.Adam(brain.modules_list[brain.active_idx].parameters(), lr=1.5e-3)
            elif env.last_mob is not None:
                brain.update_centroid(brain.active_idx, env.last_mob)

            buffer.append((state, action, reward, next_state, float(failed)))
            if len(buffer) > 10000:
                buffer.pop(0)

            state = next_state
            total_steps += 1

            if len(buffer) >= 128 and total_steps % 2 == 0:
                net = brain.modules_list[brain.active_idx]
                target = brain.targets_list[brain.active_idx]
                net.train()

                batch = random.sample(buffer, 32)
                s, a, r, ns, f = zip(*batch)

                s_t = torch.tensor(s, dtype=torch.float32)
                a_t = torch.tensor(a, dtype=torch.long).unsqueeze(1)
                r_t = torch.tensor(r, dtype=torch.float32)
                ns_t = torch.tensor(ns, dtype=torch.float32)
                f_t = torch.tensor(f, dtype=torch.float32)

                q_pred = net(s_t).gather(1, a_t).squeeze(1)
                with torch.no_grad():
                    q_next = target(ns_t).max(1).values
                    q_target = r_t + 0.95 * q_next * (1.0 - f_t)

                loss = nn.functional.smooth_l1_loss(q_pred, q_target)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()

                with torch.no_grad():
                    for p, tp in zip(net.parameters(), target.parameters()):
                        tp.data.mul_(0.99).add_(p.data, alpha=0.01)

        if ep >= 120 and ep % 20 == 0:
            if evaluate(brain, env, world_id) >= 198.0:
                return ep + 1

    return max_episodes


# 5. LIVE ASCII VIEWER (Shows Active Specialist Module in Real Time!)
def render_pole_frame(env, last_force, mod_idx, label):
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
    header = (
        f"{AGENT_NAME} {label} | {w['name']:<7} | Mod #{mod_idx} | "
        f"Step {env.steps:3d}/{MAX_STEPS} | Angle {deg:+5.1f} deg | Thrust {last_force:+5.1f}N"
    ).ljust(86)

    lines = [header, "+" + "-" * width + "+"]
    for row in canvas:
        lines.append("|" + "".join(row) + "|")
    lines.append("|" + "".join(track) + "|")
    lines.append("+" + "-" * width + "+")
    return "\n".join(lines)


def watch_midflight_shift(brain, env, schedule, label, delay=0.05):
    brain.eval()
    shifts = dict(schedule)
    state = env.reset(shifts[0], init_state=(0.0, 0.0, 0.04, 0.0))
    print(render_pole_frame(env, 0.0, 0, label), flush=True)
    time.sleep(delay)

    failed = False
    last_force = 0.0
    mod_idx = 0
    for step_i in range(MAX_STEPS):
        if step_i > 0 and step_i in shifts:
            env.shift_world(shifts[step_i])

        action, mod_idx = brain.act(state, env.last_mob)
        last_force = FORCES[action]
        state, _, failed, timeout = env.step(action)

        if env.steps % 2 == 0 or failed or timeout:
            print("\033[10A" + render_pole_frame(env, last_force, mod_idx, label), flush=True)
            time.sleep(delay)
        if failed or timeout:
            break

    route = " -> ".join(WORLDS[w]["name"] for _, w in schedule)
    if failed:
        print(f"--> {AGENT_NAME} CRASHED during {route} ({WORLDS[env.world_id]['name']}) at step {env.steps}/{MAX_STEPS}!\n")
    else:
        print(f"--> {AGENT_NAME} SURVIVED BLIND {route} for {MAX_STEPS}/{MAX_STEPS} steps!\n")


# ==============================================================================
# RUN KESTREL-3: AUTONOMOUS NEUROGENESIS (Moon -> Earth -> Jupiter)
# ==============================================================================
random.seed(42)
torch.manual_seed(42)

env = BlindGravityEnv()
kestrel3 = KestrelGrowingBrain()

print(f"=== {AGENT_NAME} | AUTONOMOUS NEUROGENESIS (Starts at {kestrel3.param_count():,} params, ZERO Replay) ===")

scores = []
for w_id in range(3):
    eps_used = train_world_growing(kestrel3, env, w_id)
    row = [evaluate(kestrel3, env, i) for i in range(3)]
    scores.append(row)
    summary = " | ".join(f"{WORLDS[i]['name']}: {row[i]:5.1f}/200" for i in range(3))
    print(f"After {WORLDS[w_id]['name']:<7} ({eps_used:3d} eps, {kestrel3.param_count():,} params) -> {summary}")

avg = (sum(scores[2]) / 3.0) / MAX_STEPS * 100.0
bwt = (sum(scores[2][i] - scores[i][i] for i in range(2)) / 2.0) / MAX_STEPS * 100.0
print(f"\n{AGENT_NAME} Final Avg: {avg:.1f}% | BWT: {bwt:+.1f}% | Final Params: {kestrel3.param_count():,} ({len(kestrel3.modules_list)} specialists)")
print("Learned Felt-Mobility Centroids:", [round(c, 3) for c in kestrel3.centroids])

torch.save(
    {"state_dict": kestrel3.state_dict(), "centroids": kestrel3.centroids},
    "kestrel_v3_growing.pt",
)
print("Saved growing brain to kestrel_v3_growing.pt\n")

input(f"Press Enter to watch {AGENT_NAME} dynamically switch specialists mid-flight...")
print()

watch_midflight_shift(kestrel3, env, [(0, 0), (65, 1), (130, 2)], label="FWD")
watch_midflight_shift(kestrel3, env, [(0, 2), (65, 1), (130, 0)], label="REV")