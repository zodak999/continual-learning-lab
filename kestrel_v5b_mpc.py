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

AGENT_NAME = "KESTREL-5B"
FORCES = [-55.0, -10.0, -2.0, 2.0, 10.0, 55.0]

WORLDS = [
    {"name": "MOON",    "g": 1.62,  "mc": 0.20, "mp": 0.04},
    {"name": "EARTH",   "g": 9.81,  "mc": 1.00, "mp": 0.10},
    {"name": "JUPITER", "g": 24.80, "mc": 5.00, "mp": 1.00},
    {"name": "MARS",    "g": 3.71,  "mc": 0.45, "mp": 0.06},  # Unseen zero-shot test
]

TAU = 0.02
MAX_ANGLE = 0.2094
MAX_X = 2.4
MAX_STEPS = 200
MPC_HORIZON = 10  # 0.20s physics imagination lookahead

NOVELTY_THRESH = 0.45   # Inertial distance -> Neurogenesis
NOVELTY_PATIENCE = 5
SWITCH_PATIENCE = 3     # Consecutive frames matching another known centroid -> Context Switch
RECON_THRESH = 0.25     # World-Model L1 surprise -> Selective In-Place Reconsolidation
RECON_PATIENCE = 6
BLEND_TEMP = 0.15       # Soft world-model blending temperature


def slog(val):
    return math.copysign(math.log1p(abs(val)), val) / 4.0


def inv_slog_t(y):
    """Differentiable-safe inverse of slog for batched PyTorch MPC rollouts."""
    y_clamped = torch.clamp(y, -1.7, 1.7)
    return torch.sign(y_clamped) * torch.expm1(y_clamped.abs() * 4.0)


def felt_mobility(force_cmd, obs_x_acc):
    raw = math.log((abs(obs_x_acc) + 0.5) / (abs(force_cmd) + 0.5)) / 2.0
    return max(-1.5, min(1.5, raw))


def build_mpc_candidates(horizon=MPC_HORIZON):
    """
    Build 126 structured candidate thrust sequences:
      - 6 constant holds
      - 30 sequences each switching at step 1, 2, 3, or 5 (supports counter-steering & braking)
    """
    n_act = len(FORCES)
    seqs = []
    for a0 in range(n_act):
        seqs.append([a0] * horizon)
        for sw in (1, 2, 3, 5):
            for a1 in range(n_act):
                if a1 != a0:
                    seqs.append([a0] * sw + [a1] * (horizon - sw))

    first_actions = torch.tensor([s[0] for s in seqs], dtype=torch.long)
    forces_slog = torch.tensor([[slog(FORCES[a]) for a in s] for s in seqs], dtype=torch.float32)
    efforts = torch.tensor([[(FORCES[a] / 55.0) ** 2 for a in s] for s in seqs], dtype=torch.float32)
    return first_actions, forces_slog, efforts


SEQ_FIRST_ACTION, SEQ_FORCES_SLOG, SEQ_EFFORT = build_mpc_candidates(MPC_HORIZON)
N_SEQ = SEQ_FIRST_ACTION.shape[0]


# 1. BLIND SHIFTING-GRAVITY & MUTATING-POLARITY PHYSICS ENGINE
class BlindMutatingGravityEnv:
    def __init__(self):
        self.length = 0.5
        self.tau = TAU
        self.world_id = 0
        self.polarity = 1.0
        self.last_mob = None
        self.last_wm_pair = None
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
        return self.raw_state()

    def raw_state(self):
        return (self.x, self.x_dot, self.theta, self.theta_dot)

    def step(self, action):
        force_cmd = FORCES[action]
        applied_force = self.polarity * force_cmd  # Hidden actuator polarity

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

        self.last_mob = felt_mobility(force_cmd, obs_x_acc)
        wm_in = [prev_theta_n, prev_td_n, slog(force_cmd)]
        wm_tgt = [slog(obs_x_acc), slog(obs_theta_acc)]
        self.last_wm_pair = (wm_in, wm_tgt)

        failed = abs(self.x) > MAX_X or abs(self.theta) > MAX_ANGLE
        timeout = self.steps >= MAX_STEPS
        return self.raw_state(), failed, timeout


# 2. KESTREL-5B: MODULAR FORWARD WORLD MODELS + ONLINE MPC PLANNER
class ForwardWorldModel(nn.Module):
    """1,250-parameter neural physics simulator: (theta, theta_dot, force_cmd) -> (x_acc, theta_acc)."""
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x):
        return self.net(x)


class KestrelMPCBrain(nn.Module):
    def __init__(self):
        super().__init__()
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
        return sum(p.numel() for p in self.world_models.parameters())

    def freeze_module(self, idx):
        if self.is_frozen[idx]:
            return
        for p in self.world_models[idx].parameters():
            p.requires_grad = False
        self.is_frozen[idx] = True

    def reconsolidate_module(self, idx):
        """Selectively unfreeze & reset ONE mutated world model in-place (zero parameter bloat)."""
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

    def soft_weights(self, mob, temperature=BLEND_TEMP):
        n = len(self.world_models)
        if mob is None:
            return [1.0] + [0.0] * (n - 1)
        dists = [abs(mob - c) if c is not None else 99.0 for c in self.centroids]
        min_d = min(dists)
        exps = [math.exp(-(d - min_d) / temperature) for d in dists]
        total = sum(exps)
        return [e / total for e in exps]

    def observe_and_adapt_structure(self, mob, wm_pair):
        """
        Autonomous structural controller (zero planet labels):
          1. Novel inertia -> Neurogenesis (freeze old WMs, grow new 1,250-param WM)
          2. Known inertia, different WM -> Context Switch
          3. Frozen WM + high prediction error -> Selective In-Place Reconsolidation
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
                for i in range(len(self.world_models)):
                    self.freeze_module(i)

                self.world_models.append(ForwardWorldModel())
                self.is_frozen.append(False)
                self.centroids.append(mob)
                self.centroid_counts.append(1)

                self.active_idx = len(self.world_models) - 1
                self.novelty_streak = 0
                print(
                    f"  >>> [NEUROGENESIS] Novel inertia felt (mob={mob:+.2f}, dist={min_dist:.2f}) "
                    f"-> Spawned World Model #{self.active_idx}! "
                    f"Params: {old_params:,} -> {self.param_count():,}"
                )
                return "NEUROGENESIS"
            return None

        self.novelty_streak = 0

        # KNOWN INERTIA: CHECK FOR CONTEXT SWITCH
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
                    f"-> Froze #{prev_idx} & Routed to World Model #{routed} (frozen={self.is_frozen[routed]})"
                )
                return "SWITCH"
            return None

        self.switch_streak = 0
        self.switch_candidate = None

        if not self.is_frozen[self.active_idx]:
            self.update_centroid(self.active_idx, mob)
            return None

        # STAGE 2: FROZEN WORLD MODEL SURPRISE -> SELECTIVE RECONSOLIDATION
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
                frozen_others = [i for i in range(len(self.world_models)) if i != idx]
                self.reconsolidate_module(idx)
                print(
                    f"  >>> [RECONSOLIDATION] World-Model surprise spiked ({surprise:.2f} > {RECON_THRESH}) "
                    f"on frozen WM #{idx}!"
                )
                print(
                    f"      Selectively unfroze & reset WM #{idx} in-place "
                    f"(Others {frozen_others} stay FROZEN | Params unchanged: {self.param_count():,})"
                )
                return "RECONSOLIDATE"

        return None

    def plan_action(self, raw_state, mob, force_idx=None):
        """
        Receding-horizon Online MPC:
        Simulates 126 thrust sequences over 10 steps (0.20s) inside the routed/blended
        Forward World Model and picks the lowest-cost first action.
        """
        x0, xd0, th0, thd0 = raw_state

        if force_idx is not None:
            weights = [1.0 if i == force_idx else 0.0 for i in range(len(self.world_models))]
        else:
            weights = self.soft_weights(mob)

        active_terms = [(i, w) for i, w in enumerate(weights) if w > 0.02]

        with torch.no_grad():
            x = torch.full((N_SEQ,), x0, dtype=torch.float32)
            x_dot = torch.full((N_SEQ,), xd0, dtype=torch.float32)
            theta = torch.full((N_SEQ,), th0, dtype=torch.float32)
            theta_dot = torch.full((N_SEQ,), thd0, dtype=torch.float32)
            total_cost = torch.zeros(N_SEQ, dtype=torch.float32)
            crashed = torch.zeros(N_SEQ, dtype=torch.bool)

            for t in range(MPC_HORIZON):
                inp = torch.stack(
                    (
                        torch.clamp(theta / MAX_ANGLE, -3.0, 3.0),
                        torch.clamp(theta_dot / 2.5, -2.0, 2.0),
                        SEQ_FORCES_SLOG[:, t],
                    ),
                    dim=1,
                )

                # Blend imagined physics in slog-space (exact on known worlds, smooth interpolation on Mars)
                pred = None
                for idx, w in active_terms:
                    p_i = self.world_models[idx](inp)
                    pred = (w * p_i) if pred is None else (pred + w * p_i)

                x_acc = inv_slog_t(pred[:, 0])
                th_acc = inv_slog_t(pred[:, 1])

                x = x + TAU * x_dot
                x_dot = x_dot + TAU * x_acc
                theta = theta + TAU * theta_dot
                theta_dot = theta_dot + TAU * th_acc

                out_of_bounds = (theta.abs() > MAX_ANGLE) | (x.abs() > MAX_X)
                crashed = crashed | out_of_bounds

                step_cost = (
                    10.0 * (theta / MAX_ANGLE) ** 2
                    + 1.8 * (theta_dot / 1.5) ** 2
                    + 1.5 * (x / MAX_X) ** 2
                    + 0.6 * (x_dot / 2.0) ** 2
                    + 0.02 * SEQ_EFFORT[:, t]
                    + crashed.float() * 100.0
                )
                total_cost = total_cost + step_cost

            # Terminal stability penalty
            total_cost = total_cost + 3.0 * (
                10.0 * (theta / MAX_ANGLE) ** 2
                + 2.5 * (theta_dot / 1.5) ** 2
                + 2.0 * (x / MAX_X) ** 2
                + 1.0 * (x_dot / 2.0) ** 2
            )

            best_seq = int(torch.argmin(total_cost).item())
            return int(SEQ_FIRST_ACTION[best_seq].item()), weights


# 3. FAIR EXAM (100% BLIND, ZERO PLANET LABELS)
EVAL_STARTS = [
    (-0.30,  0.00, -0.05,  0.00),
    ( 0.00,  0.00, -0.03,  0.05),
    ( 0.00,  0.00,  0.01, -0.02),
    ( 0.00,  0.00,  0.03, -0.05),
    ( 0.30,  0.00,  0.05,  0.00),
]


def evaluate(brain, env, world_id, polarity=1.0, force_idx=None):
    brain.eval()
    total_steps = 0
    for start in EVAL_STARTS:
        raw_state = env.reset(world_id, polarity=polarity, init_state=start)
        for _ in range(MAX_STEPS):
            action, _ = brain.plan_action(raw_state, env.last_mob, force_idx=force_idx)
            raw_state, failed, timeout = env.step(action)
            if failed or timeout:
                break
        total_steps += env.steps
    return total_steps / len(EVAL_STARTS)


# 4. FAST ONLINE WORLD-MODEL TRAINING (No Q-Learning, Pure Dynamics Learning!)
def make_wm_opt(brain, idx):
    return optim.Adam(brain.world_models[idx].parameters(), lr=4e-3, weight_decay=1e-4)


def update_world_model(wm, opt, buffer, steps=1):
    if len(buffer) < 16:
        return
    wm.train()
    batch_size = min(32, len(buffer))
    for _ in range(steps):
        batch = random.sample(buffer, batch_size)
        wi, wt = zip(*batch)
        wi_t = torch.tensor(wi, dtype=torch.float32)
        wt_t = torch.tensor(wt, dtype=torch.float32)
        loss = F.smooth_l1_loss(wm(wi_t), wt_t)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(wm.parameters(), 5.0)
        opt.step()


def train_phase_mpc(brain, env, world_id, polarity=1.0, max_episodes=60):
    buffer = []
    train_ep = 0
    total_steps = 0
    opt = None if brain.is_frozen[brain.active_idx] else make_wm_opt(brain, brain.active_idx)

    for ep in range(max_episodes):
        raw_state = env.reset(world_id, polarity=polarity)
        done = False

        while not done:
            idx = brain.active_idx
            if brain.is_frozen[idx]:
                # Frozen specialist plans honestly while monitoring prediction surprise
                action, _ = brain.plan_action(raw_state, env.last_mob, force_idx=idx)
            else:
                # Motor babbling decays rapidly as soon as ~220 transitions are collected
                eps = max(0.05, 1.0 - len(buffer) / 220.0)
                if len(buffer) < 60 or random.random() < eps:
                    action = random.randint(0, len(FORCES) - 1)
                else:
                    action, _ = brain.plan_action(raw_state, env.last_mob, force_idx=idx)

            next_state, failed, timeout = env.step(action)
            done = failed or timeout

            event = brain.observe_and_adapt_structure(env.last_mob, env.last_wm_pair)
            if event in ("NEUROGENESIS", "RECONSOLIDATE"):
                buffer.clear()
                train_ep = 0
                opt = make_wm_opt(brain, brain.active_idx)
            elif event == "SWITCH":
                buffer.clear()
                opt = None if brain.is_frozen[brain.active_idx] else make_wm_opt(brain, brain.active_idx)

            if (
                not brain.is_frozen[brain.active_idx]
                and brain.novelty_streak == 0
                and brain.switch_streak == 0
                and env.last_wm_pair is not None
            ):
                buffer.append(env.last_wm_pair)
                if len(buffer) > 4000:
                    buffer.pop(0)

            raw_state = next_state
            total_steps += 1

            # Continuous online dynamics refinement mid-episode
            if not brain.is_frozen[brain.active_idx] and opt is not None and total_steps % 4 == 0:
                update_world_model(brain.world_models[brain.active_idx], opt, buffer, steps=2)

        if not brain.is_frozen[brain.active_idx] and opt is not None:
            # Post-episode dynamics consolidation
            update_world_model(brain.world_models[brain.active_idx], opt, buffer, steps=40)
            train_ep += 1

            if len(buffer) >= 120 and train_ep >= 3 and train_ep % 2 == 0:
                if evaluate(brain, env, world_id, polarity=polarity) >= 198.0:
                    return ep + 1, len(buffer)

    return max_episodes, len(buffer)


# 5. LIVE ASCII VIEWER (Online MPC Flying Through Normal & Inverted Worlds)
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
    pol_tag = "INV" if env.polarity < 0 else "NRM"
    w0 = int(round(weights[0] * 100)) if len(weights) > 0 else 0
    w1 = int(round(weights[1] * 100)) if len(weights) > 1 else 0
    w2 = int(round(weights[2] * 100)) if len(weights) > 2 else 0
    header = (
        f"{AGENT_NAME} {label} | {w['name']:<7}({pol_tag}) | WM M:{w0:2d}% E:{w1:2d}% J:{w2:2d}% | "
        f"Step {env.steps:3d}/{MAX_STEPS} | {deg:+5.1f} deg | Cmd {last_force:+5.1f}N"
    ).ljust(98)

    lines = [header, "+" + "-" * width + "+"]
    for row in canvas:
        lines.append("|" + "".join(row) + "|")
    lines.append("|" + "".join(track) + "|")
    lines.append("+" + "-" * width + "+")
    return "\n".join(lines)


def watch_mpc_flight(brain, env, schedule, label, delay=0.04):
    """schedule: list of (step_index, world_id, polarity)."""
    brain.eval()
    shifts = {s: (w, p) for s, w, p in schedule}
    w0, p0 = shifts[0]
    raw_state = env.reset(w0, polarity=p0, init_state=(0.0, 0.0, 0.04, 0.0))
    init_w = [1.0] + [0.0] * (len(brain.world_models) - 1)
    print(render_pole_frame(env, 0.0, init_w, label), flush=True)
    time.sleep(delay)

    failed = False
    last_force = 0.0
    weights = init_w
    for step_i in range(MAX_STEPS):
        if step_i > 0 and step_i in shifts:
            w_new, p_new = shifts[step_i]
            env.shift_world(w_new, polarity=p_new)

        action, weights = brain.plan_action(raw_state, env.last_mob)
        last_force = FORCES[action]
        raw_state, failed, timeout = env.step(action)

        if env.steps % 2 == 0 or failed or timeout:
            print("\033[10A" + render_pole_frame(env, last_force, weights, label), flush=True)
            time.sleep(delay)
        if failed or timeout:
            break

    route = " -> ".join(f"{WORLDS[w]['name']}({'INV' if p < 0 else 'NRM'})" for _, w, p in schedule)
    if failed:
        print(f"--> {AGENT_NAME} CRASHED during {route} at step {env.steps}/{MAX_STEPS}!\n")
    else:
        print(f"--> {AGENT_NAME} SURVIVED BLIND {route} for {MAX_STEPS}/{MAX_STEPS} steps via pure MPC!\n")


# ==============================================================================
# RUN KESTREL-5B: CONTINUAL WORLD-MODEL PLANNER (ONLINE MPC)
# ==============================================================================
random.seed(42)
torch.manual_seed(42)

env = BlindMutatingGravityEnv()
kestrel5b = KestrelMPCBrain()

print(
    f"=== {AGENT_NAME} | CONTINUAL WORLD-MODEL PLANNER (Online MPC, {N_SEQ} trajectories x {MPC_HORIZON} steps) ==="
)
print(f"    Starts at {kestrel5b.param_count():,} params (NO Q-network, NO policy weights!)\n")

t_start = time.time()
total_eps_p13 = 0

# Phases 1-3: Moon -> Earth -> Jupiter
for w_id in range(3):
    eps_used, trans_used = train_phase_mpc(kestrel5b, env, w_id, polarity=1.0)
    total_eps_p13 += eps_used
    row = [evaluate(kestrel5b, env, i, polarity=1.0) for i in range(3)]
    summary = " | ".join(f"{WORLDS[i]['name']}: {row[i]:5.1f}/200" for i in range(3))
    print(
        f"After {WORLDS[w_id]['name']:<7} ({eps_used:2d} eps, {trans_used:4d} steps, "
        f"{kestrel5b.param_count():,} params) -> {summary}"
    )

# Zero-Shot Mars Test via Blended World-Model Imagination (before Earth mutates)
print("\n=== ZERO-SHOT TRANSFER TEST: UNSEEN MARS (Blended Physics Imagination!) ===")
mars_blend = evaluate(kestrel5b, env, 3, polarity=1.0)
s_m = env.reset(3, polarity=1.0, init_state=(0.0, 0.0, 0.04, 0.0))
a0, _ = kestrel5b.plan_action(s_m, env.last_mob)
env.step(a0)
mw = kestrel5b.soft_weights(env.last_mob)
print(
    f"  Mars Felt Mobility: {env.last_mob:+.3f} -> WM Blend: "
    f"Moon {mw[0]*100:.0f}% | Earth {mw[1]*100:.0f}% | Jupiter {mw[2]*100:.0f}%"
)
print(f"  {AGENT_NAME} Zero-Shot Mars (0 training episodes): {mars_blend:5.1f}/200\n")

# Phase 4: SILENT WORLD MUTATION — Earth Thrusters Inverted!
print("--- SILENT WORLD MUTATION: EARTH THRUSTERS INVERTED (Fast World-Model Reconsolidation) ---")
pre_inv = evaluate(kestrel5b, env, 1, polarity=-1.0)
print(f"Before Adaptation (Frozen WM #1) -> EARTH(INV): {pre_inv:5.1f}/200")

eps_recon, trans_recon = train_phase_mpc(kestrel5b, env, 1, polarity=-1.0)

moon_f = evaluate(kestrel5b, env, 0, polarity=1.0)
earth_inv_f = evaluate(kestrel5b, env, 1, polarity=-1.0)
jup_f = evaluate(kestrel5b, env, 2, polarity=1.0)

elapsed = time.time() - t_start
final_avg = ((moon_f + earth_inv_f + jup_f) / 3.0) / MAX_STEPS * 100.0
unaffected_bwt = (((moon_f - 200.0) + (jup_f - 200.0)) / 2.0) / MAX_STEPS * 100.0

print(
    f"After RECON   ({eps_recon:2d} eps, {trans_recon:4d} steps, {kestrel5b.param_count():,} params) -> "
    f"MOON(NRM): {moon_f:5.1f}/200 | EARTH(INV): {earth_inv_f:5.1f}/200 | JUPITER(NRM): {jup_f:5.1f}/200"
)
print(f"\n{AGENT_NAME} Final Avg (Mutated Universe): {final_avg:.1f}% | Unaffected BWT: {unaffected_bwt:+.1f}%")
print(
    f"Sample Efficiency vs Kestrel-4: Phases 1-3 = {total_eps_p13} eps (was 480) | "
    f"Inverted Earth Recon = {eps_recon} eps (was 161!)"
)
print(
    f"Final Params: {kestrel5b.param_count():,} "
    f"({100.0 * (1.0 - kestrel5b.param_count() / 17352):.1f}% smaller than Kestrel-4 | Wall time: {elapsed:.1f}s)"
)

torch.save(
    {
        "state_dict": kestrel5b.state_dict(),
        "centroids": kestrel5b.centroids,
        "num_models": len(kestrel5b.world_models),
    },
    "kestrel_v5b_mpc.pt",
)
print("Saved Kestrel-5B checkpoint to kestrel_v5b_mpc.pt\n")

input(f"Press Enter to watch {AGENT_NAME} fly MOON(NRM) -> EARTH(INV) -> JUPITER(NRM) via pure MPC...")
print()

watch_mpc_flight(
    kestrel5b,
    env,
    [(0, 0, 1.0), (65, 1, -1.0), (130, 2, 1.0)],
    label="MPC-MUT",
)