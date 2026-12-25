from collections import deque
import math
import os
import random
import time
import torch
import torch.nn as nn
import torch.optim as optim

os.system("")  # Smooth in-place animation in PowerShell

AGENT_NAME = "KESTREL-4"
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

FLUSH_THRESH = 0.55     # 1-frame sensory flush threshold
NOVELTY_THRESH = 0.45   # Inertial distance -> Neurogenesis (spawn new module)
NOVELTY_PATIENCE = 5
SWITCH_PATIENCE = 3     # Consecutive frames matching another known module -> route switch
RECON_THRESH = 0.28     # World-model L1 error -> Selective Reconsolidation (unfreeze & rewire)
RECON_PATIENCE = 8


def slog(val):
    return math.copysign(math.log1p(abs(val)), val) / 4.0


def felt_mobility(force_cmd, obs_x_acc):
    """Scale-invariant inertial ratio (sign-blind, so inverted thrusters keep the same mob)."""
    raw = math.log((abs(obs_x_acc) + 0.5) / (abs(force_cmd) + 0.5)) / 2.0
    return max(-1.5, min(1.5, raw))


# 1. BLIND SHIFTING-GRAVITY & MUTATING-POLARITY PHYSICS ENGINE
class BlindMutatingGravityEnv:
    def __init__(self):
        self.length = 0.5
        self.tau = 0.02
        self.world_id = 0
        self.polarity = 1.0  # +1.0 normal thrusters, -1.0 silently inverted thrusters
        self.history = deque(maxlen=HISTORY_LEN)
        self.last_mob = None
        self.last_wm_pair = None
        self.flush_steps = []
        self.reset(0, polarity=1.0)

    def shift_world(self, world_id, polarity=1.0):
        self.world_id = world_id
        self.polarity = polarity
        cfg = WORLDS[world_id]
        self.g = cfg["g"]
        self.mc = cfg["mc"]
        self.mp = cfg["mp"]

    def reset(self, world_id, polarity=1.0, init_state=None):
        self.shift_world(world_id, polarity=polarity)
        if init_state is None:
            self.x = random.uniform(-1.0, 1.0)
            self.x_dot = random.uniform(-0.15, 0.15)
            self.theta = random.uniform(-0.05, 0.05)
            self.theta_dot = random.uniform(-0.05, 0.05)
        else:
            self.x, self.x_dot, self.theta, self.theta_dot = init_state

        self.steps = 0
        self.last_mob = None
        self.last_wm_pair = None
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
        force_cmd = FORCES[action]
        applied_force = self.polarity * force_cmd  # Hidden actuator mutation!

        prev_x_dot = self.x_dot
        prev_theta_dot = self.theta_dot
        prev_theta_n = self.theta / MAX_ANGLE
        prev_td_n = max(-2.0, min(2.0, self.theta_dot / 2.5))

        costheta = math.cos(self.theta)
        sintheta = math.sin(self.theta)
        total_mass = self.mc + self.mp
        polemass_length = self.mp * self.length

        temp = (applied_force + polemass_length * (self.theta_dot ** 2) * sintheta) / total_mass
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
        mob = felt_mobility(force_cmd, obs_x_acc)

        # Agent only sees what it COMMANDED (force_cmd) and what it FELT (obs_acc)
        wm_in = [prev_theta_n, prev_td_n, slog(force_cmd)]
        wm_tgt = [slog(obs_x_acc), slog(obs_theta_acc)]
        self.last_wm_pair = (wm_in, wm_tgt)

        reading = (slog(force_cmd), slog(obs_x_acc), slog(obs_theta_acc), mob)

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


# 2. KESTREL-4 ARCHITECTURE: NEUROGENESIS + WORLD-MODEL RECONSOLIDATION
class SpecialistModule(nn.Module):
    """5,638-parameter policy specialist."""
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


class ForwardWorldModel(nn.Module):
    """146-parameter internal physics predictor: (theta, theta_dot, force_cmd) -> (x_acc, theta_acc)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 24),
            nn.ReLU(),
            nn.Linear(24, 2),
        )

    def forward(self, x):
        return self.net(x)


class KestrelReconBrain(nn.Module):
    def __init__(self):
        super().__init__()
        self.modules_list = nn.ModuleList([SpecialistModule()])
        self.targets_list = nn.ModuleList([SpecialistModule()])
        self.targets_list[0].load_state_dict(self.modules_list[0].state_dict())
        self.world_models = nn.ModuleList([ForwardWorldModel()])

        self.is_frozen = [False]
        self.centroids = [None]
        self.centroid_counts = [0]

        self.active_idx = 0
        self.novelty_streak = 0
        self.switch_streak = 0
        self.switch_candidate = None
        self.recon_streak = 0

    def param_count(self):
        policy_p = sum(p.numel() for p in self.modules_list.parameters())
        wm_p = sum(p.numel() for p in self.world_models.parameters())
        return policy_p + wm_p

    def freeze_module(self, idx):
        if self.is_frozen[idx]:
            return
        for p in self.modules_list[idx].parameters():
            p.requires_grad = False
        for p in self.world_models[idx].parameters():
            p.requires_grad = False
        self.is_frozen[idx] = True

    def reconsolidate_module(self, idx):
        """Selectively unfreeze & rewire ONE mutated specialist in-place (zero parameter bloat)."""
        new_mod = SpecialistModule()
        new_tgt = SpecialistModule()
        new_tgt.load_state_dict(new_mod.state_dict())
        self.modules_list[idx] = new_mod
        self.targets_list[idx] = new_tgt
        self.world_models[idx] = ForwardWorldModel()
        self.is_frozen[idx] = False
        self.recon_streak = 0

    def update_centroid(self, idx, mob):
        c = self.centroids[idx]
        n = self.centroid_counts[idx]
        self.centroids[idx] = mob if c is None else (c * n + mob) / (n + 1)
        self.centroid_counts[idx] = min(n + 1, 500)

    def route(self, mob):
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

    def observe_and_adapt_structure(self, mob, wm_pair):
        """
        Fully autonomous structural controller (zero task labels):
          1. Novel inertia -> Neurogenesis (freeze old, grow new specialist)
          2. Known inertia, different module -> Context switch (freeze old, route to known)
          3. Frozen module + high world-model surprise -> Selective Reconsolidation (rewire in-place)
        """
        if mob is None:
            return None

        if self.centroids[self.active_idx] is None:
            self.update_centroid(self.active_idx, mob)
            return None

        min_dist = min(abs(mob - c) for c in self.centroids if c is not None)

        # STAGE 1: INERTIAL NOVELTY -> NEUROGENESIS
        if min_dist > NOVELTY_THRESH:
            self.novelty_streak += 1
            self.switch_streak = 0
            self.recon_streak = 0

            if self.novelty_streak >= NOVELTY_PATIENCE:
                old_params = self.param_count()
                for i in range(len(self.modules_list)):
                    self.freeze_module(i)

                new_mod = SpecialistModule()
                new_tgt = SpecialistModule()
                new_tgt.load_state_dict(new_mod.state_dict())
                self.modules_list.append(new_mod)
                self.targets_list.append(new_tgt)
                self.world_models.append(ForwardWorldModel())
                self.is_frozen.append(False)
                self.centroids.append(mob)
                self.centroid_counts.append(1)

                self.active_idx = len(self.modules_list) - 1
                self.novelty_streak = 0
                print(
                    f"  >>> [NEUROGENESIS] Novel inertia felt (mob={mob:+.2f}, dist={min_dist:.2f}) "
                    f"-> Spawned Specialist #{self.active_idx}! "
                    f"Params: {old_params:,} -> {self.param_count():,}"
                )
                return "NEUROGENESIS"
            return None

        self.novelty_streak = 0

        # KNOWN INERTIA: CHECK IF WE TELEPORTED TO ANOTHER KNOWN REGIME
        routed = self.route(mob)
        if routed != self.active_idx:
            if routed == self.switch_candidate:
                self.switch_streak += 1
            else:
                self.switch_candidate = routed
                self.switch_streak = 1

            if self.switch_streak >= SWITCH_PATIENCE:
                prev_idx = self.active_idx
                self.freeze_module(prev_idx)
                self.active_idx = routed
                self.switch_streak = 0
                self.switch_candidate = None
                self.recon_streak = 0
                print(
                    f"  >>> [CONTEXT SWITCH] Known inertia felt (mob={mob:+.2f}) "
                    f"-> Froze #{prev_idx} & Routed to Specialist #{routed} (frozen={self.is_frozen[routed]})"
                )
                return "SWITCH"
            return None

        self.switch_streak = 0
        self.switch_candidate = None

        # ACTIVE MODULE MATCHES CURRENT REGIME
        if not self.is_frozen[self.active_idx]:
            self.update_centroid(self.active_idx, mob)
            return None

        # STAGE 2: FROZEN MODULE + WORLD-MODEL PREDICTION ERROR -> SELECTIVE RECONSOLIDATION
        if wm_pair is not None:
            wm_in, wm_tgt = wm_pair
            with torch.no_grad():
                pred = self.world_models[self.active_idx](torch.tensor(wm_in, dtype=torch.float32))
                tgt = torch.tensor(wm_tgt, dtype=torch.float32)
                surprise = torch.abs(pred - tgt).mean().item()

            if surprise > RECON_THRESH:
                self.recon_streak += 1
            else:
                self.recon_streak = 0

            if self.recon_streak >= RECON_PATIENCE:
                idx = self.active_idx
                frozen_others = [i for i in range(len(self.modules_list)) if i != idx]
                self.reconsolidate_module(idx)
                print(
                    f"  >>> [RECONSOLIDATION] World-Model surprise spiked ({surprise:.2f} > {RECON_THRESH}) "
                    f"on frozen Specialist #{idx}!"
                )
                print(
                    f"      Selectively unfroze & rewired #{idx} in-place "
                    f"(Others {frozen_others} stay FROZEN | Params unchanged: {self.param_count():,})"
                )
                return "RECONSOLIDATE"

        return None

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


def evaluate(brain, env, world_id, polarity=1.0):
    brain.eval()
    total_steps = 0
    for start in EVAL_STARTS:
        state = env.reset(world_id, polarity=polarity, init_state=start)
        for _ in range(MAX_STEPS):
            action, _ = brain.act(state, env.last_mob)
            state, _, failed, timeout = env.step(action)
            if failed or timeout:
                break
        total_steps += env.steps
    return total_steps / len(EVAL_STARTS)


# 4. CONTINUAL TRAINING LOOP (NEUROGENESIS + SELECTIVE RECONSOLIDATION)
def make_specialist_opt(brain, idx):
    params = list(brain.modules_list[idx].parameters()) + list(brain.world_models[idx].parameters())
    return optim.Adam(params, lr=1.5e-3)


def train_phase_kestrel4(brain, env, world_id, polarity=1.0, max_episodes=420):
    buffer = []
    total_steps = 0
    train_ep = 0
    opt = None if brain.is_frozen[brain.active_idx] else make_specialist_opt(brain, brain.active_idx)

    for ep in range(max_episodes):
        state = env.reset(world_id, polarity=polarity)
        done = False

        while not done:
            idx = brain.active_idx
            if brain.is_frozen[idx]:
                # Frozen specialist acts honestly with its mastered policy while monitoring surprise
                with torch.no_grad():
                    q_vals = brain.modules_list[idx](torch.tensor(state, dtype=torch.float32))
                    action = int(torch.argmax(q_vals).item())
            else:
                eps = max(0.05, 1.0 - train_ep / 180.0)
                if random.random() < eps:
                    action = random.randint(0, len(FORCES) - 1)
                else:
                    with torch.no_grad():
                        q_vals = brain.modules_list[idx](torch.tensor(state, dtype=torch.float32))
                        action = int(torch.argmax(q_vals).item())

            next_state, reward, failed, timeout = env.step(action)
            done = failed or timeout

            event = brain.observe_and_adapt_structure(env.last_mob, env.last_wm_pair)
            if event in ("NEUROGENESIS", "RECONSOLIDATE"):
                buffer.clear()
                train_ep = 0
                opt = make_specialist_opt(brain, brain.active_idx)
            elif event == "SWITCH":
                buffer.clear()
                opt = None if brain.is_frozen[brain.active_idx] else make_specialist_opt(brain, brain.active_idx)

            # Stream-safe buffer: only store transitions when active module is unfrozen & stable
            if (
                not brain.is_frozen[brain.active_idx]
                and brain.novelty_streak == 0
                and brain.switch_streak == 0
                and env.last_wm_pair is not None
            ):
                wm_in, wm_tgt = env.last_wm_pair
                buffer.append((state, action, reward, next_state, float(failed), wm_in, wm_tgt))
                if len(buffer) > 10000:
                    buffer.pop(0)

            state = next_state
            total_steps += 1

            if (
                not brain.is_frozen[brain.active_idx]
                and opt is not None
                and len(buffer) >= 128
                and total_steps % 2 == 0
            ):
                idx = brain.active_idx
                net = brain.modules_list[idx]
                target = brain.targets_list[idx]
                wm = brain.world_models[idx]
                net.train()
                wm.train()

                batch = random.sample(buffer, 32)
                s, a, r, ns, f, wi, wt = zip(*batch)

                s_t = torch.tensor(s, dtype=torch.float32)
                a_t = torch.tensor(a, dtype=torch.long).unsqueeze(1)
                r_t = torch.tensor(r, dtype=torch.float32)
                ns_t = torch.tensor(ns, dtype=torch.float32)
                f_t = torch.tensor(f, dtype=torch.float32)
                wi_t = torch.tensor(wi, dtype=torch.float32)
                wt_t = torch.tensor(wt, dtype=torch.float32)

                q_pred = net(s_t).gather(1, a_t).squeeze(1)
                with torch.no_grad():
                    q_next = target(ns_t).max(1).values
                    q_target = r_t + 0.95 * q_next * (1.0 - f_t)

                q_loss = nn.functional.smooth_l1_loss(q_pred, q_target)
                wm_loss = nn.functional.smooth_l1_loss(wm(wi_t), wt_t)
                loss = q_loss + wm_loss

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                nn.utils.clip_grad_norm_(wm.parameters(), 5.0)
                opt.step()

                with torch.no_grad():
                    for p, tp in zip(net.parameters(), target.parameters()):
                        tp.data.mul_(0.99).add_(p.data, alpha=0.01)

        if not brain.is_frozen[brain.active_idx]:
            train_ep += 1
            if train_ep >= 120 and train_ep % 20 == 0:
                if evaluate(brain, env, world_id, polarity=polarity) >= 198.0:
                    return ep + 1

    return max_episodes


# 5. LIVE ASCII VIEWER (Surviving Silent Shift Through Mutated Inverted Earth!)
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
    pol_tag = "INV" if env.polarity < 0 else "NRM"
    header = (
        f"{AGENT_NAME} {label} | {w['name']:<7}({pol_tag}) | Mod #{mod_idx} | "
        f"Step {env.steps:3d}/{MAX_STEPS} | Angle {deg:+5.1f} deg | Cmd {last_force:+5.1f}N"
    ).ljust(90)

    lines = [header, "+" + "-" * width + "+"]
    for row in canvas:
        lines.append("|" + "".join(row) + "|")
    lines.append("|" + "".join(track) + "|")
    lines.append("+" + "-" * width + "+")
    return "\n".join(lines)


def watch_mutated_shift(brain, env, schedule, label, delay=0.05):
    """schedule: list of (step_index, world_id, polarity)."""
    brain.eval()
    shifts = {s: (w, p) for s, w, p in schedule}
    w0, p0 = shifts[0]
    state = env.reset(w0, polarity=p0, init_state=(0.0, 0.0, 0.04, 0.0))
    print(render_pole_frame(env, 0.0, 0, label), flush=True)
    time.sleep(delay)

    failed = False
    last_force = 0.0
    mod_idx = 0
    for step_i in range(MAX_STEPS):
        if step_i > 0 and step_i in shifts:
            w_new, p_new = shifts[step_i]
            env.shift_world(w_new, polarity=p_new)

        action, mod_idx = brain.act(state, env.last_mob)
        last_force = FORCES[action]
        state, _, failed, timeout = env.step(action)

        if env.steps % 2 == 0 or failed or timeout:
            print("\033[10A" + render_pole_frame(env, last_force, mod_idx, label), flush=True)
            time.sleep(delay)
        if failed or timeout:
            break

    route = " -> ".join(f"{WORLDS[w]['name']}({'INV' if p < 0 else 'NRM'})" for _, w, p in schedule)
    if failed:
        print(f"--> {AGENT_NAME} CRASHED during {route} at step {env.steps}/{MAX_STEPS}!")
    else:
        print(f"--> {AGENT_NAME} SURVIVED BLIND {route} for {MAX_STEPS}/{MAX_STEPS} steps!")
    print(f"    [Sensory Flushes auto-triggered at steps: {env.flush_steps}]\n")


# ==============================================================================
# RUN KESTREL-4: NEUROGENESIS (Phases 1-3) + SELECTIVE RECONSOLIDATION (Phase 4)
# ==============================================================================
random.seed(42)
torch.manual_seed(42)

env = BlindMutatingGravityEnv()
kestrel4 = KestrelReconBrain()

print(f"=== {AGENT_NAME} | NEUROGENESIS + WORLD-MODEL RECONSOLIDATION (Starts at {kestrel4.param_count():,} params) ===")

# Phases 1-3: Normal Moon -> Normal Earth -> Normal Jupiter
for w_id in range(3):
    eps_used = train_phase_kestrel4(kestrel4, env, w_id, polarity=1.0)
    row = [evaluate(kestrel4, env, i, polarity=1.0) for i in range(3)]
    summary = " | ".join(f"{WORLDS[i]['name']}: {row[i]:5.1f}/200" for i in range(3))
    print(f"After {WORLDS[w_id]['name']:<7} ({eps_used:3d} eps, {kestrel4.param_count():,} params) -> {summary}")

# Phase 4: SILENT MUTATION — Earth's thrusters invert polarity while inertia stays identical!
print("\n--- SILENT WORLD MUTATION: EARTH THRUSTERS INVERTED (Same gravity/mass, reversed thrust!) ---")
pre_inv_earth = evaluate(kestrel4, env, 1, polarity=-1.0)
print(f"Before Adaptation (Frozen Kestrel-3 behavior) -> EARTH(INV): {pre_inv_earth:5.1f}/200")

eps_recon = train_phase_kestrel4(kestrel4, env, 1, polarity=-1.0)

moon_final = evaluate(kestrel4, env, 0, polarity=1.0)
earth_inv_final = evaluate(kestrel4, env, 1, polarity=-1.0)
jupiter_final = evaluate(kestrel4, env, 2, polarity=1.0)

print(
    f"After RECON   ({eps_recon:3d} eps, {kestrel4.param_count():,} params) -> "
    f"MOON(NRM): {moon_final:5.1f}/200 | EARTH(INV): {earth_inv_final:5.1f}/200 | JUPITER(NRM): {jupiter_final:5.1f}/200"
)

final_avg = ((moon_final + earth_inv_final + jupiter_final) / 3.0) / MAX_STEPS * 100.0
unaffected_bwt = (((moon_final - 200.0) + (jupiter_final - 200.0)) / 2.0) / MAX_STEPS * 100.0
print(f"\n{AGENT_NAME} Final Avg (Mutated Universe): {final_avg:.1f}% | Unaffected Worlds BWT: {unaffected_bwt:+.1f}%")
print(f"Final Params: {kestrel4.param_count():,} ({len(kestrel4.modules_list)} specialists, ZERO bloat on reconsolidation)")

torch.save(
    {
        "state_dict": kestrel4.state_dict(),
        "centroids": kestrel4.centroids,
        "num_specialists": len(kestrel4.modules_list),
    },
    "kestrel_v4_recon.pt",
)
print("Saved Kestrel-4 checkpoint to kestrel_v4_recon.pt\n")

input(f"Press Enter to watch {AGENT_NAME} survive MOON(NRM) -> EARTH(INV) -> JUPITER(NRM) blind...")
print()

watch_mutated_shift(
    kestrel4,
    env,
    [(0, 0, 1.0), (65, 1, -1.0), (130, 2, 1.0)],
    label="MUT-FWD",
)