"""Fast Neural Intent Gate & Shared Embedding Cache for Kestrel v0.20.0."""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

INTENT_LABELS = ("CHAT", "TEACH_FACT", "CORRECT_FACT", "TEACH_SKILL", "FORGET_MEMORY")

CALIBRATION_SAMPLES = [
    # --- CHAT (questions, commands, recall queries, general knowledge, hard negatives) ---
    ("hi", "CHAT"),
    ("hello how are you doing today", "CHAT"),
    ("thanks appreciate it", "CHAT"),
    ("whats my name", "CHAT"),
    ("who am i", "CHAT"),
    ("what food do i like", "CHAT"),
    ("do i like rice", "CHAT"),
    ("whats my backup drone callsign and frequency", "CHAT"),
    ("my lab server port again", "CHAT"),
    ("who is my emergency contact", "CHAT"),
    ("what is the codename of Project Alpha", "CHAT"),
    ("what port does my telemetry server run on", "CHAT"),
    ("what frequency does the primary drone use", "CHAT"),
    ("which hangar bay stores the prototype", "CHAT"),
    ("what is my project codename", "CHAT"),
    ("what is the volume of a sphere with radius 5", "CHAT"),
    ("calculate the surface area of a sphere with radius 4", "CHAT"),
    ("convert 25 degrees celsius to fahrenheit", "CHAT"),
    ("convert 100 degrees fahrenheit to celsius", "CHAT"),
    ("calculate the hypotenuse of 3 and 4", "CHAT"),
    ("what is the capital of France", "CHAT"),
    ("explain how gradient descent works", "CHAT"),
    ("i forgot my keys at home today", "CHAT"),
    ("i forgot what time the meeting starts", "CHAT"),
    ("can you help me debug a python loop", "CHAT"),
    ("tell me a quick joke", "CHAT"),
    ("what did i tell you earlier about my project", "CHAT"),

    # --- TEACH_FACT (sharing new personal facts, identities, preferences, details) ---
    ("my name is Zodak", "TEACH_FACT"),
    ("call me Alex from now on", "TEACH_FACT"),
    ("i love jollof rice", "TEACH_FACT"),
    ("my favorite food is rice", "TEACH_FACT"),
    ("remember that my backup drone callsign is Falcon-4 on frequency 915MHz", "TEACH_FACT"),
    ("note that my lab server runs on port 8080", "TEACH_FACT"),
    ("my emergency contact is Dr. Ada at 555-0192", "TEACH_FACT"),
    ("i am building a continual learning agent called Kestrel", "TEACH_FACT"),
    ("remember that my laptop has an RTX 4080 GPU", "TEACH_FACT"),
    ("my favorite programming language is Python", "TEACH_FACT"),
    ("i live in Nigeria", "TEACH_FACT"),
    ("my sister is moving to Japan in April", "TEACH_FACT"),
    ("keep in mind that my router IP is 192.168.1.1", "TEACH_FACT"),
    ("i prefer quiet workspaces without loud noises", "TEACH_FACT"),

    # --- CORRECT_FACT (updating, changing, or reversing an existing fact) ---
    ("actually my backup drone callsign changed to Talon-7 on frequency 433MHz", "CORRECT_FACT"),
    ("actually we changed the backup drone callsign to Talon-7", "CORRECT_FACT"),
    ("actually i hate pizza now", "CORRECT_FACT"),
    ("correction my favorite food is ramen not rice", "CORRECT_FACT"),
    ("update my lab server port to 9090", "CORRECT_FACT"),
    ("change my emergency contact to Marcus at 555-0144", "CORRECT_FACT"),
    ("scratch that my name is Marcus not Alex", "CORRECT_FACT"),
    ("no my server moved from port 8080 to port 443", "CORRECT_FACT"),
    ("my callsign is no longer Falcon-4 it is now Raptor-2", "CORRECT_FACT"),
    ("update my project codename to Kestrel-19", "CORRECT_FACT"),

    # --- TEACH_SKILL (defining or teaching a Python function/skill) ---
    ("learn a python skill called c_to_f with signature def c_to_f(c): that converts celsius to fahrenheit", "TEACH_SKILL"),
    ("learn a python skill called sphere_volume with signature def sphere_volume(r): returning volume of a sphere", "TEACH_SKILL"),
    ("teach yourself a new python function def area_rect(w, h): that returns w * h", "TEACH_SKILL"),
    ("memorize this python skill def glint(nums): that sums even integers in a list", "TEACH_SKILL"),
    ("create a python skill named f_to_c with signature def f_to_c(f): converting fahrenheit to celsius", "TEACH_SKILL"),
    ("add a new skill def hypotenuse(a, b): that computes sqrt(a**2 + b**2)", "TEACH_SKILL"),
    ("learn a skill called clamp with signature def clamp(x, lo, hi): that bounds x between lo and hi", "TEACH_SKILL"),
    ("here is a python function skill to learn: def km_to_miles(km): return round(km * 0.621371, 2)", "TEACH_SKILL"),

    # --- FORGET_MEMORY (explicitly asking Kestrel to erase/delete/unlearn stored memories or skills) ---
    ("please forget my backup drone callsign and frequency", "FORGET_MEMORY"),
    ("forget my favorite food", "FORGET_MEMORY"),
    ("forget my name", "FORGET_MEMORY"),
    ("delete the c_to_f skill", "FORGET_MEMORY"),
    ("erase my emergency contact from your memory", "FORGET_MEMORY"),
    ("unlearn my lab server port", "FORGET_MEMORY"),
    ("remove the sphere_volume skill from your weights", "FORGET_MEMORY"),
    ("wipe everything you remember about my aerospace project", "FORGET_MEMORY"),
    ("delete my stored food preference", "FORGET_MEMORY"),
    ("please unlearn the glint function", "FORGET_MEMORY"),
]

_WRITE_CUES = (
    "remember", "note that", "keep in mind", "actually", "correction",
    "update ", "change ", "scratch that", "no longer", "from now on",
    "call me ", "teach yourself", "learn a ", "memorize ", "forget ",
    "delete ", "erase ", "unlearn ", "remove ", "wipe ",
)

_QUESTION_STARTS = (
    "what ", "what's ", "whats ", "who ", "who's ", "whos ",
    "where ", "where's ", "wheres ", "when ", "which ", "how ",
    "is ", "are ", "do ", "does ", "did ", "can ", "could ", "would ",
    "convert ", "calculate ", "compute ",
)


def install_embed_cache(router, max_size=32):
    """Wrap router.embed_intent with a lightweight cache so gate + skill + fact share 1 forward pass."""
    if getattr(router, "_kestrel_cache_installed", False):
        return router

    raw_embed = router.embed_intent
    cache = {}
    order = []

    def cached_embed(text):
        key = str(text)
        hit = cache.get(key)
        if hit is not None:
            return hit
        emb = raw_embed(text)
        cache[key] = emb
        order.append(key)
        if len(order) > max_size:
            old = order.pop(0)
            cache.pop(old, None)
        return emb

    def clear_cache():
        cache.clear()
        order.clear()

    router.embed_intent = cached_embed
    router.clear_embed_cache = clear_cache
    router._kestrel_cache_installed = True
    return router


class NeuralIntentGate:
    """Zero-decode Stage-1 intent classifier over proportional hidden states with LLM escalation."""

    def __init__(self, router, device="cuda", conf_thresh=0.72, margin_thresh=0.20):
        self.router = install_embed_cache(router)
        self.device = device
        self.conf_thresh = conf_thresh
        self.margin_thresh = margin_thresh
        self.dim = int(self.router.bg_mean.shape[0])
        self.head = nn.Linear(self.dim, len(INTENT_LABELS)).to(self.device)
        self.calibrated = False
        self.calibrate()

    def calibrate(self, epochs=160, lr=5e-2):
        t0 = time.perf_counter()
        lbl_to_idx = {lbl: i for i, lbl in enumerate(INTENT_LABELS)}
        xs, ys = [], []
        for text, lbl in CALIBRATION_SAMPLES:
            xs.append(self.router.embed_intent(text).detach().float())
            ys.append(lbl_to_idx[lbl])
        X = torch.stack(xs, dim=0).to(self.device)
        y = torch.tensor(ys, dtype=torch.long, device=self.device)

        with torch.enable_grad():
            self.head = nn.Linear(self.dim, len(INTENT_LABELS)).to(self.device)
            self.head.train()
            opt = torch.optim.AdamW(self.head.parameters(), lr=lr, weight_decay=4e-2)
            for _ in range(epochs):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(self.head(X), y)
                loss.backward()
                opt.step()
        self.head.eval()
        self.calibrated = True
        if hasattr(self.router, "clear_embed_cache"):
            self.router.clear_embed_cache()
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"  [NeuralIntentGate] Calibrated 5-way probe ({len(CALIBRATION_SAMPLES)} anchors, dim={self.dim}) in {ms:.0f} ms", flush=True)

    @staticmethod
    def _needs_context_escalation(user_msg, history):
        if not history:
            return False
        last = history[-1]
        if last.get("role") == "assistant" and "?" in last.get("content", ""):
            if len((user_msg or "").split()) <= 6:
                return True
        return False

    @staticmethod
    def _is_interrogative_query(user_msg):
        s = (user_msg or "").strip().lower()
        if not s:
            return False
        if any(cue in s for cue in _WRITE_CUES):
            return False
        return s.endswith("?") or any(s.startswith(p) for p in _QUESTION_STARTS)

    def predict(self, user_msg, history=None):
        """Returns (intent_or_ESCALATE, confidence, margin, latency_ms, detail)."""
        t0 = time.perf_counter()
        if self._needs_context_escalation(user_msg, history):
            ms = (time.perf_counter() - t0) * 1000.0
            return "ESCALATE", 0.0, 0.0, ms, "ctx_followup"

        with torch.no_grad():
            emb = self.router.embed_intent(user_msg).float().to(self.device)
            probs = F.softmax(self.head(emb), dim=-1)
            top2_vals, top2_idx = torch.topk(probs, k=2)
            p1 = float(top2_vals[0].item())
            p2 = float(top2_vals[1].item())
            margin = p1 - p2
            pred = INTENT_LABELS[int(top2_idx[0].item())]

        ms = (time.perf_counter() - t0) * 1000.0
        if pred in ("TEACH_FACT", "CORRECT_FACT") and self._is_interrogative_query(user_msg):
            return "ESCALATE", p1, margin, ms, f"question_guard:{pred}"
        if p1 >= self.conf_thresh and margin >= self.margin_thresh:
            return pred, p1, margin, ms, "neural"
        return "ESCALATE", p1, margin, ms, f"low_conf:{pred}"

    def state_dict(self):
        return {
            "head": {k: v.detach().cpu() for k, v in self.head.state_dict().items()},
            "conf_thresh": self.conf_thresh,
            "margin_thresh": self.margin_thresh,
        }

    def load_state_dict(self, sd):
        if not sd or "head" not in sd:
            return
        self.head.load_state_dict({k: v.to(self.device) for k, v in sd["head"].items()})
        self.head.eval()
        self.conf_thresh = float(sd.get("conf_thresh", self.conf_thresh))
        self.margin_thresh = float(sd.get("margin_thresh", self.margin_thresh))
        self.calibrated = True
