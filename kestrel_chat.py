from collections import deque
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F

os.system("")  # Smooth in-place ANSI animation in PowerShell

CKPT_PATH = "kestrel_v5_lora.pt"
FORCES = [-55.0, -10.0, -2.0, 2.0, 10.0, 55.0]
MAX_ANGLE = 0.2094
MAX_X = 2.4
MAX_STEPS = 200
HISTORY_LEN = 3
FLUSH_THRESH = 0.55
BLEND_TEMP = 0.15

PRESET_PLANETS = {
    "moon":    {"name": "MOON",    "g": 1.62,  "mc": 0.20, "mp": 0.04, "trained": True},
    "mars":    {"name": "MARS",    "g": 3.71,  "mc": 0.45, "mp": 0.06, "trained": False},
    "venus":   {"name": "VENUS",   "g": 8.87,  "mc": 0.90, "mp": 0.09, "trained": False},
    "earth":   {"name": "EARTH",   "g": 9.81,  "mc": 1.00, "mp": 0.10, "trained": True},
    "saturn":  {"name": "SATURN",  "g": 10.44, "mc": 1.40, "mp": 0.18, "trained": False},
    "neptune": {"name": "NEPTUNE", "g": 11.15, "mc": 2.00, "mp": 0.30, "trained": False},
    "jupiter": {"name": "JUPITER", "g": 24.80, "mc": 5.00, "mp": 1.00, "trained": True},
}

EVAL_STARTS = [
    (-0.30,  0.00, -0.05,  0.00),
    ( 0.00,  0.00, -0.03,  0.05),
    ( 0.00,  0.00,  0.01, -0.02),
    ( 0.00,  0.00,  0.03, -0.05),
    ( 0.30,  0.00,  0.05,  0.00),
]


def slog(val):
    return math.copysign(math.log1p(abs(val)), val) / 4.0


def felt_mobility(force, obs_x_acc):
    raw = math.log((abs(obs_x_acc) + 0.5) / (abs(force) + 0.5)) / 2.0
    return max(-1.5, min(1.5, raw))


# 1. PHYSICS ENGINE (Supports any preset or custom planet config)
class InteractiveGravityEnv:
    def __init__(self):
        self.length = 0.5
        self.tau = 0.02
        self.cfg = PRESET_PLANETS["moon"]
        self.history = deque(maxlen=HISTORY_LEN)
        self.last_mob = None
        self.flush_steps = []
        self.reset(PRESET_PLANETS["moon"])

    def shift_cfg(self, cfg):
        self.cfg = cfg
        self.g = cfg["g"]
        self.mc = cfg["mc"]
        self.mp = cfg["mp"]

    def reset(self, cfg, init_state=None):
        self.shift_cfg(cfg)
        if init_state is None:
            self.x = random.uniform(-0.3, 0.3)
            self.x_dot = random.uniform(-0.05, 0.05)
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
        return self._state(), failed, timeout


# 2. KESTREL-5A MOTOR BRAIN (Exact architecture matching kestrel_v5_lora.pt)
class BaseTrunk(nn.Module):
    def __init__(self, obs_dim=16, hidden_dim=64, action_dim=len(FORCES)):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)


class EmptyAdapter(nn.Module):
    is_lora = False


class LoRABlock(nn.Module):
    def __init__(self, in_dim, out_dim, rank=4):
        super().__init__()
        self.A = nn.Parameter(torch.randn(rank, in_dim) * 0.08)
        self.B = nn.Parameter(torch.zeros(out_dim, rank))
        self.db = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        return F.linear(F.linear(x, self.A), self.B) + self.db


class LoRAAdapter(nn.Module):
    is_lora = True

    def __init__(self, obs_dim=16, hidden_dim=64, action_dim=len(FORCES), rank=4):
        super().__init__()
        self.b1 = LoRABlock(obs_dim, hidden_dim, rank)
        self.b2 = LoRABlock(hidden_dim, hidden_dim, rank)
        self.b3 = LoRABlock(hidden_dim, action_dim, rank)


class KestrelLoRABrain(nn.Module):
    def __init__(self, num_adapters=3, rank=4):
        super().__init__()
        self.rank = rank
        self.base_net = BaseTrunk()
        self.target_base = BaseTrunk()
        self.adapters = nn.ModuleList([EmptyAdapter()])
        self.target_adapters = nn.ModuleList([EmptyAdapter()])
        for _ in range(num_adapters - 1):
            self.adapters.append(LoRAAdapter(rank=rank))
            self.target_adapters.append(LoRAAdapter(rank=rank))
        self.centroids = [None] * num_adapters

    def param_count(self):
        return sum(p.numel() for p in self.base_net.parameters()) + sum(
            p.numel() for p in self.adapters.parameters()
        )

    def forward_expert(self, x, idx):
        ad = self.adapters[idx]
        h1 = self.base_net.fc1(x)
        if ad.is_lora:
            h1 = h1 + ad.b1(x)
        h1 = F.relu(h1)

        h2 = self.base_net.fc2(h1)
        if ad.is_lora:
            h2 = h2 + ad.b2(h1)
        h2 = F.relu(h2)

        out = self.base_net.fc3(h2)
        if ad.is_lora:
            out = out + ad.b3(h2)
        return out

    def soft_weights(self, mob, temperature=BLEND_TEMP):
        n = len(self.adapters)
        if mob is None:
            return [1.0] + [0.0] * (n - 1)
        dists = [abs(mob - c) if c is not None else 99.0 for c in self.centroids]
        min_d = min(dists)
        exps = [math.exp(-(d - min_d) / temperature) for d in dists]
        total = sum(exps)
        return [e / total for e in exps]

    def act(self, state, mob):
        s_t = torch.tensor(state, dtype=torch.float32)
        with torch.no_grad():
            weights = self.soft_weights(mob)
            q_blend = None
            for i, w in enumerate(weights):
                if w > 1e-3:
                    q_i = self.forward_expert(s_t, i)
                    q_blend = w * q_i if q_blend is None else q_blend + w * q_i
            return int(torch.argmax(q_blend).item()), weights


def load_kestrel(path=CKPT_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find '{path}'. Run 'python kestrel_v5_lora.py' first to generate it."
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    brain = KestrelLoRABrain(num_adapters=ckpt["num_adapters"], rank=ckpt["rank"])
    brain.load_state_dict(ckpt["state_dict"])
    brain.centroids = ckpt["centroids"]
    brain.eval()
    return brain


# 3. LIVE ASCII VIEWER & TELEMETRY RUNNER
def render_frame(env, last_force, weights):
    width, height = 41, 6
    canvas = [[" " for _ in range(width)] for _ in range(height)]
    cart_col = max(2, min(width - 3, int(round((env.x + MAX_X) / (2 * MAX_X) * (width - 5))) + 2))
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
    w0, w1, w2 = (int(round(w * 100)) for w in weights[:3])
    header = (
        f"KESTREL-5A | {env.cfg['name']:<7} (g={env.g:5.2f}) | "
        f"Blend M:{w0:2d}% E:{w1:2d}% J:{w2:2d}% | Step {env.steps:3d}/{MAX_STEPS} | "
        f"{deg:+5.1f} deg | {last_force:+5.1f}N"
    ).ljust(98)

    lines = [header, "+" + "-" * width + "+"]
    lines.extend("|" + "".join(r) + "|" for r in canvas)
    lines.append("|" + "".join(track) + "|")
    lines.append("+" + "-" * width + "+")
    return "\n".join(lines)


def run_mission(brain, env, planet_cfgs, animate=True, delay=0.035):
    """Execute a real blind PyTorch flight across 1 or more planets and return telemetry."""
    n_legs = len(planet_cfgs)
    leg_len = max(1, MAX_STEPS // n_legs)
    shifts = {i * leg_len: cfg for i, cfg in enumerate(planet_cfgs)}

    state = env.reset(planet_cfgs[0], init_state=(0.0, 0.0, 0.04, 0.0))
    weights = [1.0, 0.0, 0.0]
    last_force = 0.0
    failed = False
    peak_angle = 0.0
    mobs = []
    blend_history = []
    step0_force = None

    if animate:
        print()
        print(render_frame(env, 0.0, weights), flush=True)
        time.sleep(delay)

    for step_i in range(MAX_STEPS):
        if step_i > 0 and step_i in shifts:
            env.shift_cfg(shifts[step_i])

        action, weights = brain.act(state, env.last_mob)
        last_force = FORCES[action]
        if step_i == 0:
            step0_force = last_force

        state, failed, timeout = env.step(action)
        peak_angle = max(peak_angle, abs(math.degrees(env.theta)))
        if env.last_mob is not None:
            mobs.append(env.last_mob)
            blend_history.append(weights)

        if animate and (env.steps % 2 == 0 or failed or timeout):
            print("\033[10A" + render_frame(env, last_force, weights), flush=True)
            time.sleep(delay)

        if failed or timeout:
            break

    if animate:
        print()

    avg_blend = [
        round(100.0 * sum(b[i] for b in blend_history) / max(1, len(blend_history)), 1)
        for i in range(3)
    ]
    return {
        "route": " -> ".join(c["name"] for c in planet_cfgs),
        "survived": not failed,
        "steps": env.steps,
        "max_steps": MAX_STEPS,
        "final_planet": env.cfg["name"],
        "final_angle_deg": round(math.degrees(env.theta), 2),
        "peak_angle_deg": round(peak_angle, 2),
        "step0_probe_N": step0_force,
        "avg_mob": round(sum(mobs) / max(1, len(mobs)), 3),
        "avg_blend_pct": {"moon": avg_blend[0], "earth": avg_blend[1], "jupiter": avg_blend[2]},
        "flush_steps": list(env.flush_steps),
    }


def run_benchmark(brain, env):
    results = {}
    for key in ("moon", "mars", "earth", "jupiter"):
        cfg = PRESET_PLANETS[key]
        total = 0
        for start in EVAL_STARTS:
            state = env.reset(cfg, init_state=start)
            for _ in range(MAX_STEPS):
                action, _ = brain.act(state, env.last_mob)
                state, failed, timeout = env.step(action)
                if failed or timeout:
                    break
            total += env.steps
        results[cfg["name"]] = round(total / len(EVAL_STARTS), 1)
    return results


# 4. OPTIONAL LLM VOICE BOX (Auto-detects Gemini API -> Local Ollama -> Built-in Console)
class VoiceBox:
    def __init__(self, brain):
        self.brain = brain
        self.mode = "built-in"
        self.model = None
        self.api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        self.history = []

        if self.api_key:
            self.mode = "gemini"
            self.model = os.environ.get("GEMINI_MODEL", "gemini-helium").strip()
        else:
            ollama_model = self._detect_ollama()
            if ollama_model:
                self.mode = "ollama"
                self.model = ollama_model

    def _detect_ollama(self):
        try:
            req = urllib.request.Request("http://localhost:11434/api/tags")
            with urllib.request.urlopen(req, timeout=1.2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = data.get("models", [])
                if models:
                    return models[0]["name"]
        except Exception:
            return None
        return None

    def _system_prompt(self, last_telemetry):
        centroids = [round(c, 3) for c in self.brain.centroids]
        return (
            "You are Kestrel-5A, an 8,130-parameter continual-learning physics agent "
            "(5,638-param frozen BaseTrunk + two 1,246-param Rank-4 LoRA adapters for Earth & Jupiter; "
            f"felt-mobility centroids Moon={centroids[0]}, Earth={centroids[1]}, Jupiter={centroids[2]}). "
            "You fly blind with zero planet labels, tapping gently on Step 0 and soft-blending LoRA experts "
            "by felt inertia. Speak concisely in first person like a sharp, calm test pilot. "
            "NEVER invent telemetry; cite only the real telemetry JSON provided.\n"
            f"Latest live telemetry: {json.dumps(last_telemetry)}"
        )

    def reply(self, user_text, last_telemetry, action_note=""):
        if self.mode == "gemini":
            out = self._call_gemini(user_text, last_telemetry, action_note)
            if out:
                return out
        elif self.mode == "ollama":
            out = self._call_ollama(user_text, last_telemetry, action_note)
            if out:
                return out
        return self._builtin_reply(user_text, last_telemetry, action_note)

    def _call_gemini(self, user_text, last_telemetry, action_note):
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        prompt = user_text if not action_note else f"{user_text}\n[Live simulator result: {action_note}]"
        self.history.append({"role": "user", "parts": [{"text": prompt}]})

        thinking_level = (
            "MINIMAL"
            if any(tag in self.model for tag in ("helium", "3.6", "3.5", "3.1-flash-lite"))
            else "LOW"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": self._system_prompt(last_telemetry)}]},
            "contents": self.history[-10:],
            "generationConfig": {
                "thinkingConfig": {"thinkingLevel": thinking_level},
            },
        }
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": self.api_key,
                },
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                parts = data["candidates"][0]["content"].get("parts", [])
                text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                if not text:
                    text = parts[-1].get("text", "").strip() if parts else ""
                self.history.append({"role": "model", "parts": [{"text": text}]})
                return text
        except urllib.error.HTTPError as exc:
            self.history.pop()
            detail = exc.read().decode("utf-8", errors="ignore").strip()
            return f"[Gemini HTTP {exc.code}: {detail[:240]}]\n" + self._builtin_reply(
                user_text, last_telemetry, action_note
            )
        except Exception as exc:
            self.history.pop()
            return f"[Gemini API fallback: {exc}]\n" + self._builtin_reply(
                user_text, last_telemetry, action_note
            )

    def _call_ollama(self, user_text, last_telemetry, action_note):
        prompt = user_text if not action_note else f"{user_text}\n[Live simulator result: {action_note}]"
        self.history.append({"role": "user", "content": prompt})
        messages = [{"role": "system", "content": self._system_prompt(last_telemetry)}] + self.history[-10:]
        payload = {"model": self.model, "messages": messages, "stream": False}
        try:
            req = urllib.request.Request(
                "http://localhost:11434/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = data["message"]["content"].strip()
                self.history.append({"role": "assistant", "content": text})
                return text
        except Exception as exc:
            self.history.pop()
            return f"[Ollama fallback: {exc}]\n" + self._builtin_reply(user_text, last_telemetry, action_note)

    def _builtin_reply(self, user_text, last_telemetry, action_note):
        t = user_text.lower()
        if action_note:
            return action_note

        if any(k in t for k in ("who are you", "name", "about", "brain", "param", "stats", "status", "centroid")):
            c = [round(x, 3) for x in self.brain.centroids]
            return (
                f"I'm Kestrel-5A ({self.brain.param_count():,} total params: 5,638-param frozen BaseTrunk + "
                f"2 Rank-4 LoRA adapters at 1,246 params each). My self-discovered felt-mobility centroids are "
                f"Moon={c[0]:+.3f}, Earth={c[1]:+.3f}, Jupiter={c[2]:+.3f}. "
                f"I fly blind with zero planet labels and soft-blend adapters for unseen worlds."
            )

        if any(k in t for k in ("blend", "how did", "last flight", "telemetry", "report", "feel")):
            if not last_telemetry or "route" not in last_telemetry:
                return "No flight logged yet—tell me where to fly (e.g., 'fly on mars' or 'shift moon to mars to jupiter')."
            b = last_telemetry["avg_blend_pct"]
            verdict = "held solid" if last_telemetry["survived"] else "lost control"
            return (
                f"Last run ({last_telemetry['route']}): {verdict} at {last_telemetry['steps']}/{last_telemetry['max_steps']} steps "
                f"(peak tilt {last_telemetry['peak_angle_deg']}°, final {last_telemetry['final_angle_deg']:+}°). "
                f"Step-0 blind probe was {last_telemetry['step0_probe_N']:+.1f}N, average felt mobility {last_telemetry['avg_mob']:+.3f}, "
                f"and average LoRA blend ran Moon {b['moon']}% / Earth {b['earth']}% / Jupiter {b['jupiter']}% "
                f"(sensory flushes at {last_telemetry['flush_steps']})."
            )

        if any(k in t for k in ("planet", "world", "help", "command")):
            names = ", ".join(p["name"] for p in PRESET_PLANETS.values())
            return (
                f"Known presets: {names}. Try natural commands like:\n"
                "  • 'fly on mars' or 'fly venus'\n"
                "  • 'shift moon -> mars -> earth -> jupiter'\n"
                "  • 'test custom g=6.5 mass=0.7'\n"
                "  • 'run benchmark' | 'how did that flight go?' | 'brain stats'"
            )

        return (
            "Motor brain is idling on standby. Tell me a planet to fly ('fly on mars'), "
            "a multi-planet shift ('moon to jupiter'), a custom world ('g=14 mass=2.0'), "
            "'run benchmark', or ask about my 'brain stats' / 'last flight'."
        )


# 5. NATURAL-LANGUAGE COMMAND PARSER -> REAL PYTORCH EXECUTION
def parse_planets_in_order(text):
    """Extract preset planets in the exact order mentioned by the user."""
    lower = text.lower()
    hits = []
    for key in PRESET_PLANETS:
        for m in re.finditer(rf"\b{key}\b", lower):
            hits.append((m.start(), PRESET_PLANETS[key]))
    hits.sort(key=lambda x: x[0])
    return [cfg for _, cfg in hits]


def parse_custom_planet(text):
    """Parse custom gravity / mass like 'g=6.5 mass=0.7' or 'gravity 15 mass 2.5'."""
    g_match = re.search(r"\b(?:g|gravity)\s*[=:]?\s*([0-9]+(?:\.[0-9]+)?)", text.lower())
    m_match = re.search(r"\b(?:m|mc|mass)\s*[=:]?\s*([0-9]+(?:\.[0-9]+)?)", text.lower())
    if not g_match and not m_match:
        return None
    g_val = float(g_match.group(1)) if g_match else 9.81
    mc_val = float(m_match.group(1)) if m_match else max(0.15, round(g_val / 9.81, 2))
    mp_val = max(0.03, round(mc_val * 0.15, 2))
    return {"name": "CUSTOM", "g": g_val, "mc": mc_val, "mp": mp_val, "trained": False}


def main():
    brain = load_kestrel()
    env = InteractiveGravityEnv()
    voice = VoiceBox(brain)
    last_telemetry = None

    print("=" * 72)
    print(f"  KESTREL-5A SPLIT-BRAIN CONSOLE  ({brain.param_count():,} motor params loaded)")
    if voice.mode == "built-in":
        print("  Voice Box: Built-in Pilot Console (Tip: run Ollama or set GEMINI_API_KEY for full LLM chat)")
    else:
        print(f"  Voice Box: {voice.mode.upper()} ({voice.model}) -> grounded in live PyTorch telemetry")
    print("  Try: 'fly on mars' | 'moon -> mars -> jupiter' | 'g=6.5 mass=0.7' | 'benchmark' | 'exit'")
    print("=" * 72)

    while True:
        try:
            user_text = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nKestrel > Powering down thrusters. Catch you next flight.")
            break

        if not user_text:
            continue
        if user_text.lower() in ("exit", "quit", "bye"):
            print("Kestrel > Powering down thrusters. Catch you next flight.")
            break

        lower = user_text.lower()
        action_note = ""

        # Check for benchmark request
        if "benchmark" in lower or "stress test" in lower or "eval" in lower:
            scores = run_benchmark(brain, env)
            summary = " | ".join(f"{k}: {v}/200" for k, v in scores.items())
            action_note = f"Ran the 5-start blind benchmark -> {summary}."
            last_telemetry = {"benchmark": scores}

        else:
            # Check for custom world or preset planet flight
            custom_cfg = parse_custom_planet(user_text)
            planets = [custom_cfg] if custom_cfg else parse_planets_in_order(user_text)
            wants_flight = (
                bool(custom_cfg)
                or (
                    bool(planets)
                    and any(
                        w in lower
                        for w in ("fly", "test", "watch", "shift", "drop", "try", "go", "run", "->")
                    )
                )
                or (len(planets) >= 1 and len(lower.split()) <= 4)
            )

            if wants_flight and planets:
                silent = "silent" in lower or "fast" in lower or "no anim" in lower
                tele = run_mission(brain, env, planets, animate=not silent)
                last_telemetry = tele
                b = tele["avg_blend_pct"]
                status = "SURVIVED" if tele["survived"] else f"CRASHED on {tele['final_planet']}"
                action_note = (
                    f"{status} {tele['route']} ({tele['steps']}/{tele['max_steps']} steps, "
                    f"peak tilt {tele['peak_angle_deg']}°, final {tele['final_angle_deg']:+}°). "
                    f"Felt mobility {tele['avg_mob']:+.3f} -> LoRA blend M:{b['moon']}% E:{b['earth']}% J:{b['jupiter']}%."
                )

        response = voice.reply(user_text, last_telemetry, action_note)
        print(f"Kestrel > {response}")


if __name__ == "__main__":
    main()