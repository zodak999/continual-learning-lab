from collections import deque
import math
import os
import random
import time
import torch
import torch.nn as nn
import torch.optim as optim

os.system("")  # Smooth in-place animation in PowerShell

FORCES = [-55.0, -10.0, -2.0, 2.0, 10.0, 55.0]

WORLDS = [
    {"name": "MOON",    "g": 1.62,  "mc": 0.20, "mp": 0.04},
    {"name": "EARTH",   "g": 9.81,  "mc": 1.00, "mp": 0.10},
    {"name": "JUPITER", "g": 24.80, "mc": 5.00, "mp": 1.00},
]

MAX_ANGLE = 0.2094  # 12 degrees
MAX_X = 2.4
MAX_STEPS = 200
HISTORY_LEN = 3     # Agent feels its last 3 (force -> acceleration) reactions


def slog(val):
    """Signed log compression (lets one sensor read both 2N taps and 55N thrusts cleanly)."""
    return math.copysign(math.log1p(abs(val)), val) / 4.0


# 1. BLIND SHIFTING-GRAVITY PHYSICS ENGINE (NO PLANET ID EXPOSED TO AGENT)
class BlindGravityEnv:
    def __init__(self):
        self.length = 0.5
        self.tau = 0.02
        self.world_id = 0
        self.history = deque(maxlen=HISTORY_LEN)
        self.reset(0)

    def shift_world(self, world_id):
        """Silently swap gravity & mass mid-flight without resetting or warning the agent."""
        self.world_id = world_id
        cfg = WORLDS[world_id]
        self.g = cfg["g"]
        self.mc = cfg["mc"]
        self.mp = cfg["mp"]

    def reset(self, world_id, init_state=None):
        self.shift_world(world_id)
        if init_state is None:
            self.x = random.uniform(-0.2, 0.2)
            self.x_dot = random.uniform(-0.05, 0.05)
            self.theta = random.uniform(-0.05, 0.05)
            self.theta_dot = random.uniform(-0.05, 0.05)
        else:
            self.x, self.x_dot, self.theta, self.theta_dot = init_state

        self.steps = 0
        self.history.clear()
        for _ in range(HISTORY_LEN):
            self.history.append((0.0, 0.0, 0.0))
        return self._state()

    def _state(self):
        # 100% BLIND: Only raw kinematics + 3-step proprioceptive feel. ZERO world_id.
        obs = [
            self.x / MAX_X,
            max(-2.0, min(2.0, self.x_dot / 3.0)),
            self.theta / MAX_ANGLE,
            max(-2.0, min(2.0, self.theta_dot / 2.5)),
        ]
        for f_s, xa_s, ta_s in self.history:
            obs.extend((f_s, xa_s, ta_s))
        return obs  # 4 + 3*3 = 13 inputs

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

        # Record how the physical world reacted to our last push
        obs_x_acc = (self.x_dot - prev_x_dot) / self.tau
        obs_theta_acc = (self.theta_dot - prev_theta_dot) / self.tau
        self.history.append((slog(force), slog(obs_x_acc), slog(obs_theta_acc)))

        failed = abs(self.x) > MAX_X or abs(self.theta) > MAX_ANGLE
        timeout = self.steps >= MAX_STEPS

        if failed:
            return self._state(), -5.0, True, False

        reward = 1.0 - 0.5 * abs(self.theta / MAX_ANGLE) - 0.2 * abs(self.x / MAX_X)
        return self._state(), reward, False, timeout


# 2. BLIND BRAIN (13 inputs -> 11,238 trainable parameters)
def make_brain():
    return nn.Sequential(
        nn.Linear(13, 96),
        nn.ReLU(),
        nn.Linear(96, 96),
        nn.ReLU(),
        nn.Linear(96, len(FORCES)),
    )


# 3. BLIND HIPPOCAMPUS (Preserves both blind-probe steps 0-2 and steady control)
class BlindHippocampus:
    def __init__(self, max_memories=480):
        self.max_memories = max_memories
        self.memories = []

    def store_lived_memories(self, net, env, world_id, early_samples=48, steady_samples=112):
        net.eval()
        early_pool = []
        steady_pool = []
        test_tilts = [-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09]

        with torch.no_grad():
            for tilt in test_tilts:
                for dx in (-0.4, 0.0, 0.4):
                    state = env.reset(world_id, init_state=(dx, 0.0, tilt, 0.0))
                    for step_i in range(40):
                        q_vals = net(torch.tensor(state, dtype=torch.float32)).detach().clone()
                        if step_i <= 2:
                            early_pool.append((state, q_vals))
                        else:
                            steady_pool.append((state, q_vals))
                        action = int(torch.argmax(q_vals).item())
                        state, _, failed, timeout = env.step(action)
                        if failed or timeout:
                            break

        chosen = (
            random.sample(early_pool, min(early_samples, len(early_pool)))
            + random.sample(steady_pool, min(steady_samples, len(steady_pool)))
        )

        for item in chosen:
            if len(self.memories) < self.max_memories:
                self.memories.append(item)
            else:
                idx = random.randint(0, self.max_memories - 1)
                self.memories[idx] = item

    def sample(self, batch_size=32):
        k = min(batch_size, len(self.memories))
        batch = random.sample(self.memories, k)
        states = torch.tensor([m[0] for m in batch], dtype=torch.float32)
        q_targets = torch.stack([m[1] for m in batch])
        return states, q_targets


# 4. FAIR EXAM (Same 5 fixed starting tilts as gravity_pole.py)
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


# 5. TRAINING + SLEEP
def train_world(net, target_net, optimizer, env, world_id, hippocampus=None, max_episodes=340):
    net.train()
    buffer = []
    total_steps = 0

    for ep in range(max_episodes):
        state = env.reset(world_id)
        eps = max(0.05, 1.0 - ep / 160.0)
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
            if len(buffer) > 8000:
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

                new_loss = nn.functional.smooth_l1_loss(q_pred, q_target)

                if hippocampus is not None and len(hippocampus.memories) > 0:
                    mem_s, mem_q = hippocampus.sample(32)
                    replay_loss = nn.functional.smooth_l1_loss(net(mem_s), mem_q)
                    loss = new_loss + 2.5 * replay_loss
                else:
                    loss = new_loss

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
    if not hippocampus.memories:
        return
    net.train()
    for _ in range(cycles):
        mem_s, mem_q = hippocampus.sample(48)
        loss = nn.functional.smooth_l1_loss(net(mem_s), mem_q)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        optimizer.step()
    target_net.load_state_dict(net.state_dict())


# 6. LIVE ASCII VIEWER (Standard + Mid-Flight Blind Shift)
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
        f"{label} | {w['name']:<7} (g={w['g']:5.2f}) | "
        f"Step {env.steps:3d}/{MAX_STEPS} | Angle {deg:+5.1f} deg | Thrust {last_force:+5.1f}N"
    ).ljust(80)

    lines = [header, "+" + "-" * width + "+"]
    for row in canvas:
        lines.append("|" + "".join(row) + "|")
    lines.append("|" + "".join(track) + "|")
    lines.append("+" + "-" * width + "+")
    return "\n".join(lines)


def watch_pole(net, env, world_id, label, delay=0.04):
    net.eval()
    state = env.reset(world_id, init_state=(0.0, 0.0, 0.05, 0.0))
    print(render_pole_frame(env, 0.0, label), flush=True)
    time.sleep(delay)

    failed = False
    last_force = 0.0
    with torch.no_grad():
        for _ in range(MAX_STEPS):
            q_vals = net(torch.tensor(state, dtype=torch.float32))
            action = int(torch.argmax(q_vals).item())
            last_force = FORCES[action]
            state, _, failed, timeout = env.step(action)

            if env.steps % 2 == 0 or failed or timeout:
                print("\033[10A" + render_pole_frame(env, last_force, label), flush=True)
                time.sleep(delay)
            if failed or timeout:
                break

    if failed:
        print(f"--> CRASHED on {WORLDS[world_id]['name']} at step {env.steps}/{MAX_STEPS}!\n")
    else:
        print(f"--> BALANCED BLIND on {WORLDS[world_id]['name']} for {MAX_STEPS}/{MAX_STEPS} steps!\n")


def watch_midflight_shift(net, env, label, delay=0.05):
    """Starts on Moon, snaps to Earth at step 65, snaps to Jupiter at step 130 — ZERO warning."""
    net.eval()
    state = env.reset(0, init_state=(0.0, 0.0, 0.04, 0.0))
    print(render_pole_frame(env, 0.0, label), flush=True)
    time.sleep(delay)

    failed = False
    last_force = 0.0
    with torch.no_grad():
        for step_i in range(MAX_STEPS):
            if step_i == 65:
                env.shift_world(1)  # Silent shift -> EARTH
            elif step_i == 130:
                env.shift_world(2)  # Silent shift -> JUPITER

            q_vals = net(torch.tensor(state, dtype=torch.float32))
            action = int(torch.argmax(q_vals).item())
            last_force = FORCES[action]
            state, _, failed, timeout = env.step(action)

            if env.steps % 2 == 0 or failed or timeout:
                print("\033[10A" + render_pole_frame(env, last_force, label), flush=True)
                time.sleep(delay)
            if failed or timeout:
                break

    if failed:
        print(f"--> CRASHED during mid-flight shift ({WORLDS[env.world_id]['name']}) at step {env.steps}/{MAX_STEPS}!\n")
    else:
        print(f"--> SURVIVED BLIND MID-FLIGHT SHIFT (MOON -> EARTH -> JUPITER) {MAX_STEPS}/{MAX_STEPS}!\n")


# ==============================================================================
# EXPERIMENT A: BLIND NAIVE TRAINING (No Continual Learning)
# ==============================================================================
print("=== EXPERIMENT A: BLIND NAIVE TRAINING (Zero Planet Labels) ===")
random.seed(42)
torch.manual_seed(42)

env = BlindGravityEnv()
naive_brain = make_brain()
naive_target = make_brain()
naive_target.load_state_dict(naive_brain.state_dict())
naive_opt = optim.Adam(naive_brain.parameters(), lr=1.5e-3)

naive_scores = []
for w_id in range(3):
    eps_used = train_world(naive_brain, naive_target, naive_opt, env, w_id)
    row = [evaluate(naive_brain, env, i) for i in range(3)]
    naive_scores.append(row)
    summary = " | ".join(f"{WORLDS[i]['name']}: {row[i]:5.1f}/200" for i in range(3))
    print(f"After {WORLDS[w_id]['name']:<7} ({eps_used:3d} eps) -> {summary}")

naive_avg = (sum(naive_scores[2]) / 3.0) / MAX_STEPS * 100.0
naive_bwt = (sum(naive_scores[2][i] - naive_scores[i][i] for i in range(2)) / 2.0) / MAX_STEPS * 100.0
print(f"Blind Naive Avg: {naive_avg:.1f}% | BWT: {naive_bwt:+.1f}%\n")


# ==============================================================================
# EXPERIMENT B: BLIND CONTINUAL LEARNING (Proprioception + Hippocampus + Sleep)
# ==============================================================================
print("=== EXPERIMENT B: BLIND CONTINUAL LEARNING (Zero Planet Labels) ===")
random.seed(42)
torch.manual_seed(42)

cl_brain = make_brain()
cl_target = make_brain()
cl_target.load_state_dict(cl_brain.state_dict())
cl_opt = optim.Adam(cl_brain.parameters(), lr=1.5e-3)
hippo = BlindHippocampus(max_memories=480)

cl_scores = []
for w_id in range(3):
    eps_used = train_world(cl_brain, cl_target, cl_opt, env, w_id, hippocampus=hippo)
    hippo.store_lived_memories(cl_brain, env, w_id)
    sleep_consolidate(cl_brain, cl_target, cl_opt, hippo)
    row = [evaluate(cl_brain, env, i) for i in range(3)]
    cl_scores.append(row)
    summary = " | ".join(f"{WORLDS[i]['name']}: {row[i]:5.1f}/200" for i in range(3))
    print(f"After {WORLDS[w_id]['name']:<7} ({eps_used:3d} eps) -> {summary}")

cl_avg = (sum(cl_scores[2]) / 3.0) / MAX_STEPS * 100.0
cl_bwt = (sum(cl_scores[2][i] - cl_scores[i][i] for i in range(2)) / 2.0) / MAX_STEPS * 100.0
print(f"Blind Continual Avg: {cl_avg:.1f}% (Naive was {naive_avg:.1f}%) | BWT: {cl_bwt:+.1f}% (Naive was {naive_bwt:+.1f}%)")

torch.save(cl_brain.state_dict(), "gravity_agent_blind.pt")
print("Saved blind continual physics brain to gravity_agent_blind.pt\n")


# ==============================================================================
# LIVE VIEWER: BLIND PLANETS + LIVE MID-FLIGHT SHIFT
# ==============================================================================
input("Press Enter to watch the BLIND agent feel gravity in real time...")
print()

watch_pole(naive_brain, env, world_id=0, label="BLIND NAIVE")
watch_pole(cl_brain,    env, world_id=0, label="BLIND CL   ")
watch_pole(cl_brain,    env, world_id=1, label="BLIND CL   ")
watch_pole(cl_brain,    env, world_id=2, label="BLIND CL   ")

print("=== BONUS: LIVE MID-FLIGHT GRAVITY SHIFT (MOON -> EARTH -> JUPITER, NO WARNING) ===")
watch_midflight_shift(cl_brain, env, label="MID-FLIGHT ")