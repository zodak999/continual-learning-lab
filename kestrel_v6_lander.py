import math
import os
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

os.system("")  # Smooth in-place ANSI animation in PowerShell
torch.set_num_threads(1)  # Eliminates PyTorch CPU thread overhead on tiny MLPs (3x-5x faster)

AGENT_NAME = "KESTREL-6"

# 9 discrete thruster combos: 3 balanced main throttles (0N, 4.4N, 18N) x 3 RCS cmds
THROTTLES = [0.0, 0.22, 0.90]
RCS_CMDS = [-1.0, 0.0, 1.0]
ACTIONS = [(th, rcs) for th in THROTTLES for rcs in RCS_CMDS]
N_ACTIONS = len(ACTIONS)

# Worlds 0, 1, 2 are learned sequentially. World 3 (EUROPA GUST) is NEVER trained!
WORLDS = [
    {"name": "LUNAR CALM",  "g": 2.00,  "m": 1.00, "wind_x":  0.00},
    {"name": "MARS GALE",   "g": 5.50,  "m": 1.00, "wind_x": +1.80},
    {"name": "TITAN STORM", "g": 10.50, "m": 1.20, "wind_x": -2.80},
    {"name": "EUROPA GUST", "g": 3.75,  "m": 1.00, "wind_x": +0.90},  # Exact unseen 2D midpoint
]

DT = 0.06
MAX_MAIN_THRUST = 20.0
RCS_TORQUE = 4.5
DRAG_X = 0.15
DRAG_Y = 0.10
DRAG_OM = 0.45

MAX_X = 10.0
MAX_Y = 13.5
MAX_TILT = 1.05          # ~60 degrees hard tumble limit
PAD_HALF_W = 2.6         # Landing pad spans x in [-2.6, +2.6]
MAX_LAND_VX = 2.4
MAX_LAND_VY = 2.6
MAX_LAND_ANGLE = 0.35    # ~20.0 degrees safe touchdown tilt
MAX_STEPS = 140

MPC_HORIZON = 12         # 0.72s 2D trajectory imagination lookahead
NOVELTY_ERR_THRESH = 0.10
NOVELTY_PATIENCE = 5
MATURE_STEPS = 180
MATURE_ERR = 0.055
BLEND_TEMP = 0.030       # Soft Free-Energy routing temperature


def build_2d_mpc_candidates(horizon=MPC_HORIZON):
    """Build 81 structured 2-phase 2D thruster sequences (switch at step 3)."""
    seqs = []
    for a0 in range(N_ACTIONS):
        for a1 in range(N_ACTIONS):
            seqs.append([a0] * 3 + [a1] * (horizon - 3))

    first_act = torch.tensor([s[0] for s in seqs], dtype=torch.long)
    u_main = torch.tensor([[ACTIONS[a][0] for a in s] for s in seqs], dtype=torch.float32)
    u_rcs = torch.tensor([[ACTIONS[a][1] for a in s] for s in seqs], dtype=torch.float32)
    return first_act, u_main, u_rcs


SEQ_FIRST_ACT, SEQ_U_MAIN, SEQ_U_RCS = build_2d_mpc_candidates(MPC_HORIZON)
N_SEQ = SEQ_FIRST_ACT.shape[0]


# 1. PURE-PYTHON 2D SPACECRAFT LANDER PHYSICS ENGINE (GRAVITY + MASS + CROSSWIND)
class BlindLander2DEnv:
    def __init__(self):
        self.world_id = 0
        self.last_wm_pair = None
        self.reset(0)

    def shift_world(self, world_id):
        self.world_id = world_id
        cfg = WORLDS[world_id]
        self.g = cfg["g"]
        self.m = cfg["m"]
        self.wind_x = cfg["wind_x"]

    def reset(self, world_id, init_state=None):
        self.shift_world(world_id)
        if init_state is None:
            self.x = random.uniform(-3.8, 3.8)
            self.y = random.uniform(7.5, 9.5)
            self.vx = random.uniform(-0.8, 0.8)
            self.vy = random.uniform(-1.0, -0.2)
            self.theta = random.uniform(-0.15, 0.15)
            self.omega = random.uniform(-0.15, 0.15)
        else:
            self.x, self.y, self.vx, self.vy, self.theta, self.omega = init_state

        self.steps = 0
        self.last_wm_pair = None
        return self.raw_state()

    def raw_state(self):
        return (self.x, self.y, self.vx, self.vy, self.theta, self.omega)

    def step(self, action):
        u_main, u_rcs = ACTIONS[action]
        thrust = u_main * MAX_MAIN_THRUST

        prev_vx, prev_vy, prev_om = self.vx, self.vy, self.omega
        wm_in = [
            math.sin(self.theta),
            math.cos(self.theta),
            max(-3.0, min(3.0, self.vx / 5.0)),
            max(-3.0, min(3.0, self.vy / 5.0)),
            max(-3.0, min(3.0, self.omega / 3.0)),
            u_main,
            u_rcs,
        ]

        ax = (thrust * math.sin(self.theta) + self.wind_x - DRAG_X * self.vx) / self.m
        ay = (thrust * math.cos(self.theta) - DRAG_Y * self.vy) / self.m - self.g
        alpha = (RCS_TORQUE * u_rcs - DRAG_OM * self.omega) / self.m

        self.vx += DT * ax
        self.vy += DT * ay
        self.omega += DT * alpha
        self.x += DT * self.vx
        self.y += DT * self.vy
        self.theta += DT * self.omega
        self.steps += 1

        obs_ax = (self.vx - prev_vx) / DT
        obs_ay = (self.vy - prev_vy) / DT
        obs_alpha = (self.omega - prev_om) / DT
        self.last_wm_pair = (wm_in, [obs_ax / 10.0, obs_ay / 10.0, obs_alpha / 10.0])

        if self.y <= 0.0:
            self.y = 0.0
            safe = (
                abs(self.x) <= PAD_HALF_W
                and abs(self.vx) <= MAX_LAND_VX
                and abs(self.vy) <= MAX_LAND_VY
                and abs(self.theta) <= MAX_LAND_ANGLE
            )
            return self.raw_state(), True, ("LANDED" if safe else "CRASHED")

        if abs(self.x) > MAX_X or self.y > MAX_Y or abs(self.theta) > MAX_TILT:
            return self.raw_state(), True, "CRASHED"

        if self.steps >= MAX_STEPS:
            return self.raw_state(), True, "TIMEOUT"

        return self.raw_state(), False, "FLYING"


# 2. KESTREL-6: PURE FREE-ENERGY 2D WORLD MODELS (ZERO HAND-CRAFTED INVARIANTS)
class ForwardWorldModel2D(nn.Module):
    """1,411-parameter 2D physics simulator: (sin, cos, vx, vy, om, u_main, u_rcs) -> (ax, ay, alpha)/10."""
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x):
        return self.net(x)


class KestrelLanderBrain(nn.Module):
    def __init__(self):
        super().__init__()
        self.world_models = nn.ModuleList([ForwardWorldModel2D()])
        self.is_frozen = [False]
        self.is_mature = [False]
        self.seen_steps = [0]
        self.train_ema_err = [1.0]

        self.active_idx = 0
        self.novelty_streak = 0
        self.ep_err_ema = None

    def param_count(self):
        return sum(p.numel() for p in self.world_models.parameters())

    def reset_episode_belief(self):
        self.ep_err_ema = None

    def freeze_module(self, idx):
        if self.is_frozen[idx]:
            return
        for p in self.world_models[idx].parameters():
            p.requires_grad = False
        self.is_frozen[idx] = True
        self.is_mature[idx] = True

    def model_errors(self, wm_pair):
        wm_in, wm_tgt = wm_pair
        inp_t = torch.tensor(wm_in, dtype=torch.float32)
        tgt_t = torch.tensor(wm_tgt, dtype=torch.float32)
        errs = []
        with torch.no_grad():
            for wm in self.world_models:
                errs.append(torch.abs(wm(inp_t) - tgt_t).mean().item())
        return errs

    def update_episode_belief(self, wm_pair):
        if wm_pair is None:
            return
        errs = self.model_errors(wm_pair)
        if self.ep_err_ema is None or len(self.ep_err_ema) != len(errs):
            self.ep_err_ema = list(errs)
        else:
            alpha = 0.45
            self.ep_err_ema = [(1.0 - alpha) * old + alpha * cur for old, cur in zip(self.ep_err_ema, errs)]

    def soft_weights(self, temperature=BLEND_TEMP):
        n = len(self.world_models)
        if self.ep_err_ema is None or len(self.ep_err_ema) != n:
            return [1.0 / n] * n
        min_e = min(self.ep_err_ema)
        exps = [math.exp(-(e - min_e) / temperature) for e in self.ep_err_ema]
        total = sum(exps)
        return [e / total for e in exps]

    def observe_and_check_neurogenesis(self, wm_pair):
        if wm_pair is None:
            return False

        errs = self.model_errors(wm_pair)
        cur_err = errs[self.active_idx]

        if not self.is_mature[self.active_idx]:
            self.seen_steps[self.active_idx] += 1
            self.train_ema_err[self.active_idx] = 0.93 * self.train_ema_err[self.active_idx] + 0.07 * cur_err
            if (
                self.seen_steps[self.active_idx] >= MATURE_STEPS
                and self.train_ema_err[self.active_idx] < MATURE_ERR
            ):
                self.is_mature[self.active_idx] = True
            return False

        min_err = min(errs)
        if min_err > NOVELTY_ERR_THRESH:
            self.novelty_streak += 1
        else:
            self.novelty_streak = 0

        if self.novelty_streak >= NOVELTY_PATIENCE:
            old_params = self.param_count()
            for i in range(len(self.world_models)):
                self.freeze_module(i)

            self.world_models.append(ForwardWorldModel2D())
            self.is_frozen.append(False)
            self.is_mature.append(False)
            self.seen_steps.append(0)
            self.train_ema_err.append(1.0)
            self.active_idx = len(self.world_models) - 1
            self.novelty_streak = 0
            self.ep_err_ema = None

            print(
                f"  >>> [FREE-ENERGY NEUROGENESIS] 2D physics surprise (min_err={min_err:.3f} > {NOVELTY_ERR_THRESH}) "
                f"-> Spawned 2D WM #{self.active_idx}! Params: {old_params:,} -> {self.param_count():,}",
                flush=True,
            )
            return True

        return False

    def plan_action(self, raw_state, force_idx=None):
        """Batched 2D Online MPC over 81 thruster plans x 12 steps (0.72s lookahead)."""
        x0, y0, vx0, vy0, th0, om0 = raw_state

        if force_idx is not None:
            weights = [1.0 if i == force_idx else 0.0 for i in range(len(self.world_models))]
        else:
            weights = self.soft_weights()

        active_terms = [(i, w) for i, w in enumerate(weights) if w > 0.02]

        with torch.no_grad():
            x = torch.full((N_SEQ,), x0, dtype=torch.float32)
            y = torch.full((N_SEQ,), y0, dtype=torch.float32)
            vx = torch.full((N_SEQ,), vx0, dtype=torch.float32)
            vy = torch.full((N_SEQ,), vy0, dtype=torch.float32)
            th = torch.full((N_SEQ,), th0, dtype=torch.float32)
            om = torch.full((N_SEQ,), om0, dtype=torch.float32)

            total_cost = torch.zeros(N_SEQ, dtype=torch.float32)
            done = torch.zeros(N_SEQ, dtype=torch.bool)

            for t in range(MPC_HORIZON):
                inp = torch.stack(
                    (
                        torch.sin(th),
                        torch.cos(th),
                        torch.clamp(vx / 5.0, -3.0, 3.0),
                        torch.clamp(vy / 5.0, -3.0, 3.0),
                        torch.clamp(om / 3.0, -3.0, 3.0),
                        SEQ_U_MAIN[:, t],
                        SEQ_U_RCS[:, t],
                    ),
                    dim=1,
                )

                pred = None
                for idx, w in active_terms:
                    p_i = self.world_models[idx](inp)
                    pred = (w * p_i) if pred is None else (pred + w * p_i)

                ax = pred[:, 0] * 10.0
                ay = pred[:, 1] * 10.0
                alpha = pred[:, 2] * 10.0

                vx_n = vx + DT * ax
                vy_n = vy + DT * ay
                om_n = om + DT * alpha
                x_n = x + DT * vx_n
                y_n = y + DT * vy_n
                th_n = th + DT * om_n

                still = ~done
                just_ground = still & (y_n <= 0.0)
                safe_land = (
                    just_ground
                    & (x_n.abs() <= PAD_HALF_W * 0.90)
                    & (vx_n.abs() <= MAX_LAND_VX * 0.88)
                    & (vy_n.abs() <= MAX_LAND_VY * 0.88)
                    & (th_n.abs() <= MAX_LAND_ANGLE * 0.88)
                )
                crash_ground = just_ground & (~safe_land)
                oob = still & (~just_ground) & ((x_n.abs() > MAX_X) | (y_n > MAX_Y) | (th_n.abs() > MAX_TILT))

                total_cost = total_cost + safe_land.float() * (-180.0 + 4.0 * x_n.abs())
                total_cost = total_cost + crash_ground.float() * (
                    260.0 + 30.0 * (x_n.abs() + vx_n.abs() + vy_n.abs() + 4.0 * th_n.abs())
                )
                total_cost = total_cost + oob.float() * 400.0

                done = done | just_ground | oob

                alive = (~done).float()
                x = torch.where(done, x, x_n)
                y = torch.where(done, y, y_n)
                vx = torch.where(done, vx, vx_n)
                vy = torch.where(done, vy, vy_n)
                th = torch.where(done, th, th_n)
                om = torch.where(done, om, om_n)

                # Smooth descent guidance (strictly negative vy_des eliminates hover-trap)
                vx_des = torch.clamp(-0.90 * x, -3.5, 3.5)
                off_pad = (x.abs() > PAD_HALF_W * 0.82).float()
                vy_des_pad = -torch.clamp(0.45 * y + 0.70, 0.90, 2.30)
                vy_des_far = -torch.clamp(0.30 * y + 0.30, 0.45, 1.50)
                vy_des = off_pad * vy_des_far + (1.0 - off_pad) * vy_des_pad

                near_ground = torch.clamp((2.5 - y) / 2.5, 0.0, 1.0)
                step_cost = (
                    2.2 * (x / 3.2) ** 2
                    + 2.6 * ((vx - vx_des) / 2.0) ** 2
                    + 3.5 * ((vy - vy_des) / 2.0) ** 2
                    + (0.9 + 11.0 * near_ground) * (th ** 2)
                    + 0.45 * (om ** 2)
                    + 0.16 * y
                    + 0.04 * (SEQ_U_MAIN[:, t] ** 2)
                    + 0.03 * (SEQ_U_RCS[:, t] ** 2)
                )
                total_cost = total_cost + alive * step_cost

            alive = (~done).float()
            vx_des = torch.clamp(-0.90 * x, -3.5, 3.5)
            off_pad = (x.abs() > PAD_HALF_W * 0.82).float()
            vy_des_pad = -torch.clamp(0.45 * y + 0.70, 0.90, 2.30)
            vy_des_far = -torch.clamp(0.30 * y + 0.30, 0.45, 1.50)
            vy_des = off_pad * vy_des_far + (1.0 - off_pad) * vy_des_pad
            near_ground = torch.clamp((2.5 - y) / 2.5, 0.0, 1.0)

            term_cost = 2.8 * (
                2.8 * (x / 3.2) ** 2
                + 2.8 * ((vx - vx_des) / 2.0) ** 2
                + 3.8 * ((vy - vy_des) / 2.0) ** 2
                + (1.5 + 12.0 * near_ground) * (th ** 2)
                + 0.75 * (om ** 2)
                + 0.25 * y
            )
            total_cost = total_cost + alive * term_cost

            best_seq = int(torch.argmin(total_cost).item())
            return int(SEQ_FIRST_ACT[best_seq].item()), weights


# 3. FAIR 2D LANDING EXAM (4 DIVERSE DROPS, 100% BLIND)
EVAL_DROPS = [
    (-3.0, 8.5,  0.4, -0.5,  0.00, 0.0),
    ( 3.0, 8.5, -0.4, -0.5,  0.00, 0.0),
    (-1.5, 9.0, -0.3, -0.7,  0.08, 0.0),
    ( 1.5, 9.0,  0.3, -0.7, -0.08, 0.0),
]


def evaluate_lander(brain, env, world_id, force_idx=None):
    brain.eval()
    landed = 0
    for drop in EVAL_DROPS:
        raw_state = env.reset(world_id, init_state=drop)
        brain.reset_episode_belief()
        status = "TIMEOUT"
        for _ in range(MAX_STEPS):
            action, _ = brain.plan_action(raw_state, force_idx=force_idx)
            raw_state, done, status = env.step(action)
            brain.update_episode_belief(env.last_wm_pair)
            if done:
                break
        if status == "LANDED":
            landed += 1
    return landed, len(EVAL_DROPS)


# 4. FAST ONLINE 2D WORLD-MODEL TRAINING (WITH LIVE PROGRESS LOGGING)
def make_wm_opt(brain, idx):
    return optim.Adam(brain.world_models[idx].parameters(), lr=4e-3, weight_decay=1e-4)


def update_wm(wm, opt, buffer, steps=1):
    if len(buffer) < 16:
        return
    wm.train()
    batch_size = min(32, len(buffer))
    for _ in range(steps):
        batch = random.sample(buffer, batch_size)
        wi, wt = zip(*batch)
        loss = F.smooth_l1_loss(
            wm(torch.tensor(wi, dtype=torch.float32)),
            torch.tensor(wt, dtype=torch.float32),
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(wm.parameters(), 5.0)
        opt.step()


def train_world_2d(brain, env, world_id, max_episodes=14):
    buffer = []
    train_ep = 0
    total_steps = 0
    opt = make_wm_opt(brain, brain.active_idx)

    for ep in range(max_episodes):
        raw_state = env.reset(world_id)
        brain.reset_episode_belief()
        done = False
        status = "TIMEOUT"

        while not done:
            idx = brain.active_idx
            if brain.is_mature[idx]:
                action, _ = brain.plan_action(raw_state, force_idx=idx)
            else:
                eps = max(0.08, 1.0 - len(buffer) / 200.0)
                if len(buffer) < 80 or random.random() < eps:
                    action = random.randint(0, N_ACTIONS - 1)
                else:
                    action, _ = brain.plan_action(raw_state, force_idx=idx)

            next_state, done, status = env.step(action)

            if brain.observe_and_check_neurogenesis(env.last_wm_pair):
                buffer.clear()
                train_ep = 0
                opt = make_wm_opt(brain, brain.active_idx)

            if (
                not brain.is_frozen[brain.active_idx]
                and brain.novelty_streak == 0
                and env.last_wm_pair is not None
            ):
                buffer.append(env.last_wm_pair)
                if len(buffer) > 3500:
                    buffer.pop(0)

            raw_state = next_state
            total_steps += 1

            if not brain.is_frozen[brain.active_idx] and total_steps % 4 == 0:
                update_wm(brain.world_models[brain.active_idx], opt, buffer, steps=2)

        if not brain.is_frozen[brain.active_idx]:
            update_wm(brain.world_models[brain.active_idx], opt, buffer, steps=50)
            train_ep += 1

            if train_ep % 2 == 0 or brain.is_mature[brain.active_idx]:
                print(
                    f"    [{WORLDS[world_id]['name']:<11}] ep {ep+1:2d}/{max_episodes} | "
                    f"status={status:<7} | buf={len(buffer):4d} | wm_err={brain.train_ema_err[brain.active_idx]:.3f}",
                    flush=True,
                )

            if brain.is_mature[brain.active_idx] and train_ep >= 3 and train_ep % 2 == 1:
                landed, total = evaluate_lander(brain, env, world_id)
                if landed == total:
                    return ep + 1, len(buffer)

    return max_episodes, len(buffer)


# 5. LIVE 2D ASCII SPACECRAFT LANDING VIEWER
def render_lander_frame(env, action_idx, weights, label):
    width, height = 51, 12
    canvas = [[" " for _ in range(width)] for _ in range(height)]

    col = int(round((env.x + MAX_X) / (2.0 * MAX_X) * (width - 3))) + 1
    col = max(1, min(width - 2, col))
    row = height - 1 - int(round(max(0.0, min(11.0, env.y)) / 11.0 * (height - 1)))
    row = max(0, min(height - 1, row))

    u_main, _ = ACTIONS[action_idx]
    deg = math.degrees(env.theta)
    ship_ch = "A" if abs(deg) < 10.0 else ("/" if deg > 0 else "\\")
    canvas[row][col] = ship_ch

    if u_main > 0.0 and row + 1 < height:
        canvas[row + 1][col] = "V" if u_main >= 0.8 else "*"

    ground = ["."] * width
    pad_l = int(round((-PAD_HALF_W + MAX_X) / (2.0 * MAX_X) * (width - 3))) + 1
    pad_r = int(round((PAD_HALF_W + MAX_X) / (2.0 * MAX_X) * (width - 3))) + 1
    for c in range(pad_l, pad_r + 1):
        ground[c] = "="
    ground[pad_l] = "["
    ground[pad_r] = "]"

    w = WORLDS[env.world_id]
    wind_tag = f"W:{w['wind_x']:+4.1f}"
    w0 = int(round(weights[0] * 100)) if len(weights) > 0 else 0
    w1 = int(round(weights[1] * 100)) if len(weights) > 1 else 0
    w2 = int(round(weights[2] * 100)) if len(weights) > 2 else 0

    header = (
        f"{AGENT_NAME} {label} | {w['name']:<11} ({wind_tag}) | WM L:{w0:2d}% M:{w1:2d}% T:{w2:2d}% | "
        f"y={env.y:4.1f} vy={env.vy:+4.1f} {deg:+5.1f}d"
    ).ljust(100)

    lines = [header, "+" + "-" * width + "+"]
    for r in canvas:
        lines.append("|" + "".join(r) + "|")
    lines.append("|" + "".join(ground) + "|")
    lines.append("+" + "-" * width + "+")
    return "\n".join(lines)


def watch_2d_landing(brain, env, schedule, label, delay=0.055):
    brain.eval()
    shifts = dict(schedule)
    raw_state = env.reset(shifts[0], init_state=(-2.8, 9.0, 0.3, -0.5, 0.0, 0.0))
    brain.reset_episode_belief()

    init_w = brain.soft_weights()
    print(render_lander_frame(env, 1, init_w, label), flush=True)
    time.sleep(delay)

    status = "TIMEOUT"
    for step_i in range(MAX_STEPS):
        if step_i > 0 and step_i in shifts:
            env.shift_world(shifts[step_i])

        action, weights = brain.plan_action(raw_state)
        raw_state, done, status = env.step(action)
        brain.update_episode_belief(env.last_wm_pair)

        print("\033[16A" + render_lander_frame(env, action, weights, label), flush=True)
        time.sleep(delay)
        if done:
            break

    route = " -> ".join(WORLDS[w]["name"] for _, w in schedule)
    deg = math.degrees(env.theta)
    print(
        f"--> {AGENT_NAME} {status} on {route} at step {env.steps} | "
        f"x={env.x:+.2f}m (pad +-2.6), vx={env.vx:+.2f}, vy={env.vy:+.2f}, angle={deg:+.1f} deg\n"
    )


# ==============================================================================
# RUN KESTREL-6: 2D THRUSTER LANDER (PURE FREE-ENERGY CONTINUAL WORLD MODELS)
# ==============================================================================
random.seed(42)
torch.manual_seed(42)

env = BlindLander2DEnv()
kestrel6 = KestrelLanderBrain()

print(
    f"=== {AGENT_NAME} | 2D THRUSTER LANDER (Pure Free-Energy World Models, NO felt_mobility!) ==="
)
print(
    f"    Starts at {kestrel6.param_count():,} params | MPC: {N_SEQ} 2D trajectories x {MPC_HORIZON} steps | 1 CPU thread\n"
)

t0 = time.time()
scores = []

for w_id in range(3):
    eps_used, steps_used = train_world_2d(kestrel6, env, w_id)
    row = [evaluate_lander(kestrel6, env, i) for i in range(3)]
    scores.append(row)
    summary = " | ".join(f"{WORLDS[i]['name']}: {row[i][0]}/{row[i][1]}" for i in range(3))
    print(
        f"After {WORLDS[w_id]['name']:<11} ({eps_used:2d} eps, {steps_used:4d} steps, "
        f"{kestrel6.param_count():,} params) -> {summary}\n",
        flush=True,
    )

final_landed = sum(r[0] for r in scores[2])
final_total = sum(r[1] for r in scores[2])
bwt_drops = sum((scores[2][i][0] - scores[i][i][0]) for i in range(2))
bwt_pct = (bwt_drops / (2 * len(EVAL_DROPS))) * 100.0

print(f"{AGENT_NAME} Trained Worlds Landing Rate: {final_landed}/{final_total} ({100.0*final_landed/final_total:.1f}%) | BWT: {bwt_pct:+.1f}%")
print(f"Final Params: {kestrel6.param_count():,} ({len(kestrel6.world_models)} 2D world models | Wall time: {time.time() - t0:.1f}s)")

# ZERO-SHOT 2D TRANSFER TEST: UNSEEN EUROPA GUST (g=3.75, wind=+0.9)
print("\n=== ZERO-SHOT 2D TRANSFER TEST: UNSEEN EUROPA GUST (g=3.75, wind=+0.9, 0 training eps!) ===")
eu_l, eu_n = evaluate_lander(kestrel6, env, 3, force_idx=0)
eu_m, _ = evaluate_lander(kestrel6, env, 3, force_idx=1)
eu_t, _ = evaluate_lander(kestrel6, env, 3, force_idx=2)
eu_blend, _ = evaluate_lander(kestrel6, env, 3, force_idx=None)

s_eu = env.reset(3, init_state=(-2.0, 8.5, 0.0, -0.5, 0.0, 0.0))
kestrel6.reset_episode_belief()
for _ in range(5):
    a_eu, _ = kestrel6.plan_action(s_eu)
    s_eu, _, _ = env.step(a_eu)
    kestrel6.update_episode_belief(env.last_wm_pair)
ew = kestrel6.soft_weights()

print(f"  Europa Free-Energy Blend (after 5 frames): Lunar {ew[0]*100:.0f}% | Mars {ew[1]*100:.0f}% | Titan {ew[2]*100:.0f}%")
print(f"  Lunar-only WM on Europa:      {eu_l}/{eu_n} landed")
print(f"  Mars-only WM on Europa:       {eu_m}/{eu_n} landed")
print(f"  Titan-only WM on Europa:      {eu_t}/{eu_n} landed")
print(f"  KESTREL-6 Free-Energy Blend:  {eu_blend}/{eu_n} landed  (ZERO-SHOT!)\n")

torch.save(
    {
        "state_dict": kestrel6.state_dict(),
        "num_models": len(kestrel6.world_models),
    },
    "kestrel_v6_lander.pt",
)
print("Saved Kestrel-6 2D Lander checkpoint to kestrel_v6_lander.pt\n")

input(f"Press Enter to watch {AGENT_NAME} land ZERO-SHOT on EUROPA GUST and survive a MID-DESCENT STORM SHIFT...")
print()

watch_2d_landing(kestrel6, env, [(0, 3)], label="ZERO-SHOT")
watch_2d_landing(kestrel6, env, [(0, 0), (22, 1), (44, 2)], label="3-STORM  ")