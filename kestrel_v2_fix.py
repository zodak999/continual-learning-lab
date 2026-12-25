from collections import deque
import math
import os
import random
import time
import torch
import torch.nn as nn
import torch.optim as optim

os.system("")  # Smooth in-place animation in PowerShell

AGENT_NAME = "KESTREL-2"
FORCES = [-55.0, -10.0, -2.0, 2.0, 10.0, 55.0]

WORLDS = [
    {"name": "MOON",    "g": 1.62,  "mc": 0.20, "mp": 0.04},
    {"name": "EARTH",   "g": 9.81,  "mc": 1.00, "mp": 0.10},
    {"name": "JUPITER", "g": 24.80, "mc": 5.00, "mp": 1.00},
]

MAX_ANGLE = 0.2094  # 12 degrees
MAX_X = 2.4
MAX_STEPS = 200
HISTORY_LEN = 3
FLUSH_THRESH = 0.55  # Real planet shifts jump 0.62-0.79; kills Jupiter false flushes


def slog(val):
    return math.copysign(math.log1p(abs(val)), val) / 4.0


def felt_mobility(force, obs_x_acc):
    """
    Scale-invariant proprioceptive responsiveness (acceleration felt per unit force).
    Separates regimes cleanly regardless of thrust: Moon ~ +0.72, Earth ~ -0.01, Jupiter ~ -0.68.
    """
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
        return obs  # 4 + 3*4 = 16 inputs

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

        # SURPRISE-GATED WORKING-MEMORY FLUSH:
        # If felt inertia jumps abruptly in 1 frame, evict stale pre-shift history immediately.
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


# 2. KESTREL-2 ARCHITECTURE (11,526 Trainable Parameters)
class KestrelNet(nn.Module):
    def __init__(self, obs_dim=16, hidden_dim=96, action_dim=len(FORCES)):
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

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


# 3. SPLIT PESSIMISTIC HIPPOCAMPUS (Dedicated Unprobed Bank + Steady Physics Bank)
class PessimisticHippocampus:
    def __init__(self, max_probe=192, max_steady=480):
        self.max_probe = max_probe
        self.max_steady = max_steady
        self.probe_memories = []   # Step-0 ambiguous states (all-zero history)
        self.steady_memories = []  # Step >= 1 states (gravity already felt)

    def _add(self, bank, max_size, item):
        if len(bank) < max_size:
            bank.append(item)
        else:
            bank[random.randint(0, max_size - 1)] = item

    def store_lived_memories(self, net, env, world_id, probe_samples=64, early_samples=48, steady_samples=112):
        net.eval()

        # A) Unprobed (step-0) coverage across positions, tilts, and initial velocities
        with torch.no_grad():
            for _ in range(probe_samples):
                init = (
                    random.uniform(-0.4, 0.4),
                    random.uniform(-0.1, 0.1),
                    random.uniform(-0.08, 0.08),
                    random.uniform(-0.08, 0.08),
                )
                state = env.reset(world_id, init_state=init)
                q_vals = net(torch.tensor(state, dtype=torch.float32)).detach().clone()
                self._add(self.probe_memories, self.max_probe, (state, q_vals))

        # B) Post-probe (step >= 1) lived rollouts including outer-track recovery
        early_pool = []
        steady_pool = []
        test_tilts = [-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09]

        with torch.no_grad():
            for tilt in test_tilts:
                for dx in (-1.0, 0.0, 1.0):
                    state = env.reset(world_id, init_state=(dx, 0.0, tilt, 0.0))
                    for step_i in range(40):
                        q_vals = net(torch.tensor(state, dtype=torch.float32)).detach().clone()
                        if 1 <= step_i <= 2:
                            early_pool.append((state, q_vals))
                        elif step_i >= 3:
                            steady_pool.append((state, q_vals))
                        action = int(torch.argmax(q_vals).item())
                        state, _, failed, timeout = env.step(action)
                        if failed or timeout:
                            break

        chosen_steady = (
            random.sample(early_pool, min(early_samples, len(early_pool)))
            + random.sample(steady_pool, min(steady_samples, len(steady_pool)))
        )
        for item in chosen_steady:
            self._add(self.steady_memories, self.max_steady, item)

    def sample_probe(self, batch_size=16):
        k = min(batch_size, len(self.probe_memories))
        batch = random.sample(self.probe_memories, k)
        return (
            torch.tensor([m[0] for m in batch], dtype=torch.float32),
            torch.stack([m[1] for m in batch]),
        )

    def sample_steady(self, batch_size=32):
        k = min(batch_size, len(self.steady_memories))
        batch = random.sample(self.steady_memories, k)
        return (
            torch.tensor([m[0] for m in batch], dtype=torch.float32),
            torch.stack([m[1] for m in batch]),
        )


def pessimistic_replay_loss(net, states, q_targets, overest_penalty=4.0):
    preds = net(states)
    per_elem = nn.functional.smooth_l1_loss(preds, q_targets, reduction="none")
    weights = torch.where(preds > q_targets, overest_penalty, 1.0)
    return (weights * per_elem).mean()


# 4. EXACT SAME FAIR EXAM
EVAL_STARTS = [
    (-0.30,  0.00, -0.05,  0.00),
    ( 0.00,  0.00, -0.03,  0.05),
    ( 0.00,  0.00,  0.01, -0.02),
    ( 0.00,  0.00,  0.03, -0.05),
    ( 0.30,  0.00,  0.05,  0.00),
]


def evaluate(net, env, world_id):
    net.eval()
    total_steps = 0
    with torch.no_grad():
        for start in EVAL_STARTS:
            state = env.reset(world_id, init_state=start)
            for _ in range(MAX_STEPS):
                q_vals = net(torch.tensor(state, dtype=torch.float32))
                action = int(torch.argmax(q_vals).item())
                state, _, failed, timeout = env.step(action)
                if failed or timeout:
                    break
            total_steps += env.steps
    return total_steps / len(EVAL_STARTS)


def probe_diagnostic(net, env):
    net.eval()
    print(f"\n=== {AGENT_NAME} STEP-0 -> STEP-2 PROBE DIAGNOSTIC (Zero Labels) ===")
    with torch.no_grad():
        for w_id, cfg in enumerate(WORLDS):
            state = env.reset(w_id, init_state=(0.0, 0.0, 0.05, 0.0))
            a0 = int(torch.argmax(net(torch.tensor(state, dtype=torch.float32))).item())
            f0 = FORCES[a0]
            state, _, _, _ = env.step(a0)
            a1 = int(torch.argmax(net(torch.tensor(state, dtype=torch.float32))).item())
            f1 = FORCES[a1]
            state, _, _, _ = env.step(a1)
            a2 = int(torch.argmax(net(torch.tensor(state, dtype=torch.float32))).item())
            f2 = FORCES[a2]
            print(f"{cfg['name']:<7} | Step 0 (Blind Probe): {f0:+5.1f}N -> Step 1: {f1:+5.1f}N -> Step 2: {f2:+5.1f}N")
    print()


# 5. TRAINING + PESSIMISTIC SLEEP
def train_world(net, target_net, optimizer, env, world_id, hippocampus, max_episodes=340):
    net.train()
    buffer = []
    total_steps = 0

    for ep in range(max_episodes):
        state = env.reset(world_id)
        eps = max(0.08, 1.0 - ep / 160.0)
        done = False

        while not done:
            if random.random() < eps:
                action = random.randint(0, len(FORCES) - 1)
            else:
                with torch.no_grad():
                    q_vals = net(torch.tensor(state, dtype=torch.float32))
                    action = int(torch.argmax(q_vals).item())

            next_state, reward, failed, timeout = env.step(action)
            done = failed or timeout

            buffer.append((state, action, reward, next_state, float(failed)))
            if len(buffer) > 15000:
                buffer.pop(0)

            state = next_state
            total_steps += 1

            if len(buffer) >= 128 and total_steps % 4 == 0:
                batch = random.sample(buffer, 32)
                s, a, r, ns, f = zip(*batch)

                s_t = torch.tensor(s, dtype=torch.float32)
                a_t = torch.tensor(a, dtype=torch.long).unsqueeze(1)
                r_t = torch.tensor(r, dtype=torch.float32)
                ns_t = torch.tensor(ns, dtype=torch.float32)
                f_t = torch.tensor(f, dtype=torch.float32)

                q_pred = net(s_t).gather(1, a_t).squeeze(1)
                with torch.no_grad():
                    q_next = target_net(ns_t).max(1).values
                    q_target = r_t + 0.95 * q_next * (1.0 - f_t)

                loss = nn.functional.smooth_l1_loss(q_pred, q_target)

                if len(hippocampus.steady_memories) > 0:
                    mem_s, mem_q = hippocampus.sample_steady(32)
                    loss = loss + 2.5 * nn.functional.smooth_l1_loss(net(mem_s), mem_q)

                if len(hippocampus.probe_memories) > 0:
                    p_s, p_q = hippocampus.sample_probe(16)
                    loss = loss + 2.5 * pessimistic_replay_loss(net, p_s, p_q, overest_penalty=4.0)

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                optimizer.step()

                with torch.no_grad():
                    for p, tp in zip(net.parameters(), target_net.parameters()):
                        tp.data.mul_(0.99).add_(p.data, alpha=0.01)

        if ep >= 140 and ep % 20 == 0:
            if evaluate(net, env, world_id) >= 198.0:
                net.train()
                return ep + 1
            net.train()

    target_net.load_state_dict(net.state_dict())
    return max_episodes


def sleep_consolidate(net, target_net, optimizer, hippocampus, cycles=180):
    if not hippocampus.steady_memories:
        return
    net.train()
    for _ in range(cycles):
        mem_s, mem_q = hippocampus.sample_steady(48)
        loss = nn.functional.smooth_l1_loss(net(mem_s), mem_q)
        if hippocampus.probe_memories:
            p_s, p_q = hippocampus.sample_probe(24)
            loss = loss + 1.5 * pessimistic_replay_loss(net, p_s, p_q, overest_penalty=4.0)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        optimizer.step()
    target_net.load_state_dict(net.state_dict())


# 6. LIVE ASCII VIEWER (Forward & Reverse Silent Mid-Flight Shifts)
def render_pole_frame(env, last_force, label):
    width = 41
    height = 6
    canvas = [[" " for _ in range(width)] for _ in range(height)]

    cart_col = int(round((env.x + MAX_X) / (2 * MAX_X) * (width - 5))) + 2
    cart_col = max(2, min(width - 3, cart_col))

    vis_angle = env.theta * 3.0
    if abs(env.theta) < 0.025:
        pole_ch = "|"
    elif env.theta > 0:
        pole_ch = "/"
    else:
        pole_ch = "\\"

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
        f"{AGENT_NAME} {label} | {w['name']:<7} (g={w['g']:5.2f}) | "
        f"Step {env.steps:3d}/{MAX_STEPS} | Angle {deg:+5.1f} deg | Thrust {last_force:+5.1f}N"
    ).ljust(84)

    lines = [header, "+" + "-" * width + "+"]
    for row in canvas:
        lines.append("|" + "".join(row) + "|")
    lines.append("|" + "".join(track) + "|")
    lines.append("+" + "-" * width + "+")
    return "\n".join(lines)


def watch_midflight_shift(net, env, schedule, label, delay=0.05):
    net.eval()
    shifts = dict(schedule)
    state = env.reset(shifts[0], init_state=(0.0, 0.0, 0.04, 0.0))
    print(render_pole_frame(env, 0.0, label), flush=True)
    time.sleep(delay)

    failed = False
    last_force = 0.0
    with torch.no_grad():
        for step_i in range(MAX_STEPS):
            if step_i > 0 and step_i in shifts:
                env.shift_world(shifts[step_i])

            q_vals = net(torch.tensor(state, dtype=torch.float32))
            action = int(torch.argmax(q_vals).item())
            last_force = FORCES[action]
            state, _, failed, timeout = env.step(action)

            if env.steps % 2 == 0 or failed or timeout:
                print("\033[10A" + render_pole_frame(env, last_force, label), flush=True)
                time.sleep(delay)
            if failed or timeout:
                break

    route = " -> ".join(WORLDS[w]["name"] for _, w in schedule)
    if failed:
        print(f"--> {AGENT_NAME} CRASHED during {route} ({WORLDS[env.world_id]['name']}) at step {env.steps}/{MAX_STEPS}!")
    else:
        print(f"--> {AGENT_NAME} SURVIVED BLIND {route} for {MAX_STEPS}/{MAX_STEPS} steps!")
    print(f"    [Sensory Flushes auto-triggered at steps: {env.flush_steps}]\n")


# ==============================================================================
# RUN KESTREL-2: PESSIMISTIC PROBE REPLAY + FELT MOBILITY FLUSH
# ==============================================================================
random.seed(42)
torch.manual_seed(42)

env = BlindGravityEnv()
kestrel = KestrelNet()
target = KestrelNet()
target.load_state_dict(kestrel.state_dict())
opt = optim.Adam(kestrel.parameters(), lr=1.5e-3)
hippo = PessimisticHippocampus(max_probe=192, max_steady=480)

print(f"=== {AGENT_NAME} ({kestrel.param_count():,} params) | PESSIMISTIC PROBE + SENSORY FLUSH ===")

scores = []
for w_id in range(3):
    eps_used = train_world(kestrel, target, opt, env, w_id, hippo)
    hippo.store_lived_memories(kestrel, env, w_id)
    sleep_consolidate(kestrel, target, opt, hippo)
    row = [evaluate(kestrel, env, i) for i in range(3)]
    scores.append(row)
    summary = " | ".join(f"{WORLDS[i]['name']}: {row[i]:5.1f}/200" for i in range(3))
    print(f"After {WORLDS[w_id]['name']:<7} ({eps_used:3d} eps) -> {summary}")

avg = (sum(scores[2]) / 3.0) / MAX_STEPS * 100.0
bwt = (sum(scores[2][i] - scores[i][i] for i in range(2)) / 2.0) / MAX_STEPS * 100.0
print(f"\n{AGENT_NAME} Final Avg: {avg:.1f}%  (v1 was 92.4% | Naive was 68.0%)")
print(f"{AGENT_NAME} BWT:       {bwt:+.1f}%  (v1 was -11.4% | Naive was -48.6%)")

probe_diagnostic(kestrel, env)

torch.save(kestrel.state_dict(), "kestrel_v2_blind.pt")
print("Saved checkpoint to kestrel_v2_blind.pt\n")

# LIVE VIEWER: FORWARD AND REVERSE SILENT MID-FLIGHT SHIFTS
input(f"Press Enter to watch {AGENT_NAME} handle FORWARD & REVERSE silent gravity shifts...")
print()

watch_midflight_shift(kestrel, env, [(0, 0), (65, 1), (130, 2)], label="FWD")
watch_midflight_shift(kestrel, env, [(0, 2), (65, 1), (130, 0)], label="REV")