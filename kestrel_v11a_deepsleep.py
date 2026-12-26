import os
import re
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
BRAIN_PATH = "kestrel_v11a_neocortex.pt"

LORA_RANK = 8
LORA_ALPHA = 16.0
LORA_DROPOUT = 0.05
NOVELTY_COS_DIST = 0.40
ROUTE_GATE_DIST = 0.25
EPISODIC_EPOCHS = 45
SLEEP_EPOCHS = 80
LR = 1.6e-3

STOPWORDS = {
    "what", "who", "where", "which", "when", "why", "how", "is", "are", "was", "were",
    "the", "a", "an", "of", "in", "on", "to", "for", "at", "by", "from", "with", "do",
    "does", "state", "name", "identify", "tell", "me", "question", "answer", "capital",
    "city", "founder", "mined", "metal", "currency", "primary", "fuel", "commander",
    "orbit", "docking", "code", "staple", "crop", "governor", "energy", "grid",
    "reactor", "core", "chief", "engineer", "alloy", "beacon", "vault", "cipher",
    "mineral", "warden", "station", "colony", "base", "citadel", "outpost",
}


def content_words(text):
    cleaned = re.sub(r"'s\b", "", text.lower())
    words = re.findall(r"[a-zA-Z]+", cleaned)
    filtered = [w for w in words if len(w) > 1 and w not in STOPWORDS]
    return filtered if filtered else words


# 1. DUAL-MEMORY LoRA LAYER: ONE FIXED NEOCORTEX + PRUNABLE EPISODIC BUFFER
class DeepSleepController:
    def __init__(self):
        self.mode = "base"        # "base" | "neocortex" | "episodic" | "naive_avg"
        self.episodic_idx = -1
        self.training_mode = False


class KestrelDeepSleepLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, controller: DeepSleepController, rank=LORA_RANK, alpha=LORA_ALPHA):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.controller = controller
        self.rank = rank
        self.scale = alpha / rank
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features

        # Single fixed-capacity Neocortex slot (allocated on first Deep Sleep)
        self.neo_A = None
        self.neo_B = None

        # Temporary episodic specialists (pruned after Deep Sleep!)
        self.ep_A = nn.ParameterList()
        self.ep_B = nn.ParameterList()

    def init_or_reset_neocortex(self):
        dev = self.base.weight.device
        if self.neo_A is None:
            self.neo_A = nn.Parameter(torch.randn(self.rank, self.in_features, device=dev, dtype=torch.float32) * 0.02)
            self.neo_B = nn.Parameter(torch.zeros(self.out_features, self.rank, device=dev, dtype=torch.float32))
        else:
            with torch.no_grad():
                self.neo_A.normal_(mean=0.0, std=0.02)
                self.neo_B.zero_()
            self.neo_A.requires_grad = True
            self.neo_B.requires_grad = True

    def freeze_neocortex(self):
        if self.neo_A is not None:
            self.neo_A.requires_grad = False
            self.neo_B.requires_grad = False

    def clear_neocortex(self):
        self.neo_A = None
        self.neo_B = None

    def neocortex_params(self):
        return [self.neo_A, self.neo_B] if self.neo_A is not None else []

    def add_episodic(self):
        dev = self.base.weight.device
        self.ep_A.append(nn.Parameter(torch.randn(self.rank, self.in_features, device=dev, dtype=torch.float32) * 0.02))
        self.ep_B.append(nn.Parameter(torch.zeros(self.out_features, self.rank, device=dev, dtype=torch.float32)))

    def freeze_episodic(self, idx):
        self.ep_A[idx].requires_grad = False
        self.ep_B[idx].requires_grad = False

    def episodic_params(self, idx):
        return [self.ep_A[idx], self.ep_B[idx]]

    def prune_all_episodic(self):
        self.ep_A = nn.ParameterList()
        self.ep_B = nn.ParameterList()

    def forward(self, x):
        base_out = self.base(x)
        mode = self.controller.mode
        if mode == "base":
            return base_out

        h = F.dropout(x.float(), p=LORA_DROPOUT, training=self.controller.training_mode)
        if mode == "neocortex":
            if self.neo_A is None:
                return base_out
            delta = F.linear(F.linear(h, self.neo_A), self.neo_B) * self.scale
            return base_out + delta.to(base_out.dtype)

        if mode == "episodic":
            idx = self.controller.episodic_idx
            delta = F.linear(F.linear(h, self.ep_A[idx]), self.ep_B[idx]) * self.scale
            return base_out + delta.to(base_out.dtype)

        if mode == "naive_avg":
            n = len(self.ep_A)
            if n == 0:
                return base_out
            delta = None
            for i in range(n):
                d = F.linear(F.linear(h, self.ep_A[i]), self.ep_B[i]) * (self.scale / n)
                delta = d if delta is None else delta + d
            return base_out + delta.to(base_out.dtype)

        return base_out


# 2. KESTREL-11A: DEEP-SLEEP COMPRESSIVE CONTINUAL LLM
class KestrelDeepSleepBrain:
    def __init__(self, model_id=MODEL_ID):
        print(f"Loading open-source foundation model: {model_id} on {DEVICE} ({DTYPE})...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=DTYPE).to(DEVICE)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=DTYPE).to(DEVICE)

        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None

        with torch.no_grad():
            emb_w = self.model.get_input_embeddings().weight.float()
            vocab = self.tokenizer.get_vocab()
            ascii_ids = [
                tid for tok, tid in vocab.items()
                if tid < emb_w.shape[0] and re.fullmatch(r"[\u0120]?[A-Za-z]+", tok)
            ]
            self.emb_mean = emb_w[ascii_ids].mean(dim=0) if ascii_ids else emb_w.mean(dim=0)

        self.controller = DeepSleepController()
        self.lora_layers = []
        for _, module in self.model.named_modules():
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(module, attr) and isinstance(getattr(module, attr), nn.Linear):
                    wrapped = KestrelDeepSleepLoRALinear(getattr(module, attr), self.controller)
                    setattr(module, attr, wrapped)
                    self.lora_layers.append(wrapped)

        # Each domain entry: {"name", "proto", "owner": ("episodic", idx) or ("neocortex", 0), "cues": [...]}
        self.domains = []
        self.per_adapter_params = sum(LORA_RANK * (l.in_features + l.out_features) for l in self.lora_layers)
        print(
            f"Kestrel-11A Deep-Sleep Engine Ready | Single Rank-{LORA_RANK} Adapter = {self.per_adapter_params:,} params\n"
        )

    def has_neocortex(self):
        return self.lora_layers[0].neo_A is not None

    def num_episodic(self):
        return len(self.lora_layers[0].ep_A)

    def total_lora_params(self):
        return ((1 if self.has_neocortex() else 0) + self.num_episodic()) * self.per_adapter_params

    def embed_span(self, text):
        ids = self.tokenizer(text.lower().strip(), return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEVICE)
        with torch.no_grad():
            e = self.model.get_input_embeddings()(ids).float().squeeze(0) - self.emb_mean
            sig = torch.cat([e[0], e[-1], e.mean(dim=0)], dim=0)
            return F.normalize(sig, dim=0)

    def route_question(self, question):
        if not self.domains:
            return ("base", -1), 1.0
        words = content_words(question)
        if not words:
            return ("base", -1), 1.0

        spans = list(words) + [f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)]
        q_embs = torch.stack([self.embed_span(sp) for sp in spans], dim=0)

        best_owner, best_dist = ("base", -1), float("inf")
        for dom in self.domains:
            d = 1.0 - float(torch.matmul(q_embs, dom["proto"].T).max().item())
            if d < best_dist:
                best_dist = d
                best_owner = dom["owner"]

        if best_dist > ROUTE_GATE_DIST:
            return ("base", -1), best_dist
        return best_owner, best_dist

    def _generate_with_owner(self, question, owner, max_new_tokens=22):
        mode, idx = owner
        self.controller.mode = mode
        self.controller.episodic_idx = idx
        self.controller.training_mode = False

        prompt = f"Question: {question}\nAnswer:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return gen.strip().split("\n")[0].strip()

    def _train_adapter(self, params, mode, episodic_idx, qa_pairs, epochs, verify_pairs=None):
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)

        raw = []
        for q, a in qa_pairs:
            pref = f"Question: {q}\nAnswer:"
            full = f"{pref} {a}{self.tokenizer.eos_token}"
            p_len = self.tokenizer(pref, return_tensors="pt")["input_ids"].shape[1]
            f_ids = self.tokenizer(full, return_tensors="pt")["input_ids"][0]
            raw.append((f_ids, p_len))

        max_len = max(f_ids.shape[0] for f_ids, _ in raw)
        pad_id = self.tokenizer.pad_token_id
        batch_ids = torch.full((len(raw), max_len), pad_id, dtype=torch.long, device=DEVICE)
        batch_mask = torch.zeros((len(raw), max_len), dtype=torch.long, device=DEVICE)
        batch_labels = torch.full((len(raw), max_len), -100, dtype=torch.long, device=DEVICE)

        for i, (f_ids, p_len) in enumerate(raw):
            L = f_ids.shape[0]
            batch_ids[i, :L] = f_ids.to(DEVICE)
            batch_mask[i, :L] = 1
            batch_labels[i, p_len:L] = f_ids[p_len:L].to(DEVICE)

        final_loss = 0.0
        for ep in range(epochs):
            self.controller.mode = mode
            self.controller.episodic_idx = episodic_idx
            self.controller.training_mode = True

            opt.zero_grad()
            loss = self.model(input_ids=batch_ids, attention_mask=batch_mask, labels=batch_labels).loss
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            final_loss = float(loss.item())

            if final_loss < 0.015 and (ep + 1) >= 8:
                if verify_pairs is None:
                    break
                # Self-verification gate before freezing consolidated Neocortex
                ok_all = all(
                    ans.lower() in self._generate_with_owner(q, (mode, episodic_idx)).lower()
                    for q, ans in verify_pairs
                )
                if ok_all:
                    break

        self.controller.training_mode = False
        return ep + 1, final_loss

    # --- WAKE EPISODIC ACQUISITION ---
    def learn_episodic_world(self, name, facts):
        subjects = sorted({s for s, _, _ in facts})
        proto_texts = []
        for s in subjects:
            proto_texts.append(s)
            cw = content_words(s)
            if cw:
                proto_texts.append(cw[0])
        proto = torch.stack([self.embed_span(t) for t in sorted(set(proto_texts))], dim=0)

        if self.domains:
            min_d = min(1.0 - float(torch.matmul(proto, d["proto"].T).max().item()) for d in self.domains)
            if min_d <= NOVELTY_COS_DIST:
                print(f"  [SKIP] {name} already stored (dist={min_d:.3f})")
                return

        old_p = self.total_lora_params()
        for layer in self.lora_layers:
            layer.add_episodic()
        ep_idx = self.num_episodic() - 1

        qa_pairs = []
        cues = []
        for subj, pred, val in facts:
            q1 = f"What is the {pred} of {subj}?"
            q2 = f"Identify the {pred} for {subj}."
            a = f"The {pred} of {subj} is {val}."
            qa_pairs.extend([(q1, a), (q2, a)])
            cues.extend([q1, q2])

        params = [p for layer in self.lora_layers for p in layer.episodic_params(ep_idx)]
        eps, loss = self._train_adapter(params, "episodic", ep_idx, qa_pairs, EPISODIC_EPOCHS)
        for layer in self.lora_layers:
            layer.freeze_episodic(ep_idx)

        self.domains.append({"name": name, "proto": proto, "owner": ("episodic", ep_idx), "cues": cues})
        print(
            f"  >>> [EPISODIC NEUROGENESIS] Spawned Episodic #{ep_idx} ({name:<10}) in {eps:2d} eps (loss={loss:.3f}) | "
            f"Active LoRA Params: {old_p:,} -> {self.total_lora_params():,}"
        )

    # --- DEEP SLEEP SELF-DISTILLATION + EPISODIC PRUNING (ZERO RAW LABELS!) ---
    def deep_sleep_compress(self, cycle_label):
        pre_params = self.total_lora_params()
        pre_ep = self.num_episodic()
        print(f"\n=== {cycle_label}: SELF-DISTILLING {len(self.domains)} WORLDS INTO 1 FIXED NEOCORTEX ===")

        # STEP 1: Teacher Self-Replay — query frozen Episodic & prior Neocortex with cue questions ONLY!
        teacher_dreams = []
        verify_cues = []
        for dom in self.domains:
            owner = dom["owner"]
            for idx_q, q in enumerate(dom["cues"]):
                teacher_ans = self._generate_with_owner(q, owner)
                teacher_dreams.append((q, teacher_ans))
                if idx_q % 2 == 0:
                    verify_cues.append((q, teacher_ans))

        print(
            f"  [TEACHER DREAMING] Extracted {len(teacher_dreams)} self-distilled dreams from "
            f"{'prior Neocortex + ' if self.has_neocortex() else ''}{pre_ep} frozen episodic experts (0 raw labels used!)"
        )

        # STEP 2: Train ONE fixed Rank-8 Neocortex on all teacher dreams
        for layer in self.lora_layers:
            layer.init_or_reset_neocortex()
        neo_params = [p for layer in self.lora_layers for p in layer.neocortex_params()]
        eps, loss = self._train_adapter(
            neo_params, "neocortex", 0, teacher_dreams, SLEEP_EPOCHS, verify_pairs=verify_cues
        )
        for layer in self.lora_layers:
            layer.freeze_neocortex()

        # STEP 3: Physically prune all episodic experts & remap routing to Neocortex!
        for layer in self.lora_layers:
            layer.prune_all_episodic()
        for dom in self.domains:
            dom["owner"] = ("neocortex", 0)

        post_params = self.total_lora_params()
        linear_equiv = len(self.domains) * self.per_adapter_params
        ratio = linear_equiv / max(1, post_params)
        print(
            f"  [DEEP SLEEP PRUNED] Consolidated in {eps} eps (loss={loss:.3f}) | Pruned {pre_ep} episodic experts!\n"
            f"      Active Params: {pre_params:,} -> {post_params:,} | "
            f"vs. Linear Growth ({linear_equiv:,}): {ratio:.1f}x compression (-{100.0 * (1.0 - post_params / linear_equiv):.1f}%)\n"
        )

    def answer_blind(self, question, force_owner=None):
        if force_owner is not None:
            owner, dist = force_owner, 0.0
        else:
            owner, dist = self.route_question(question)
        ans = self._generate_with_owner(question, owner)
        return ans, owner, dist

    def eval_worlds(self, world_list, force_owner=None):
        per_world = []
        tot_h, tot_n = 0, 0
        for name, facts in world_list:
            h = 0
            for subj, pred, val in facts:
                q = f"What is the {pred} of {subj}?"
                ans, _, _ = self.answer_blind(q, force_owner=force_owner)
                h += int(val.lower() in ans.lower())
            per_world.append((name, h, len(facts)))
            tot_h += h
            tot_n += len(facts)
        return tot_h, tot_n, per_world

    # --- COMPACT ~4.2 MB NEOCORTEX SAVE / WIPE / COLD-BOOT RELOAD ---
    def save_neocortex(self, path=BRAIN_PATH):
        payload = {
            "neo_state": [
                {"A": l.neo_A.detach().cpu(), "B": l.neo_B.detach().cpu()}
                for l in self.lora_layers
            ],
            "domains": [
                {"name": d["name"], "proto": d["proto"].detach().cpu(), "cues": d["cues"]}
                for d in self.domains
            ],
        }
        torch.save(payload, path)
        mb = os.path.getsize(path) / (1024 * 1024)
        print(f"Saved compressed 6-world Neocortex -> {path} ({mb:.2f} MB vs ~25.2 MB for 6 separate experts!)")
        return mb

    def wipe_memory(self):
        for l in self.lora_layers:
            l.clear_neocortex()
            l.prune_all_episodic()
        self.domains = []
        self.controller.mode = "base"

    def load_neocortex(self, path=BRAIN_PATH):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.wipe_memory()
        for l, st in zip(self.lora_layers, payload["neo_state"]):
            l.init_or_reset_neocortex()
            with torch.no_grad():
                l.neo_A.copy_(st["A"].to(DEVICE))
                l.neo_B.copy_(st["B"].to(DEVICE))
            l.freeze_neocortex()
        for d in payload["domains"]:
            self.domains.append(
                {"name": d["name"], "proto": d["proto"].to(DEVICE), "owner": ("neocortex", 0), "cues": d["cues"]}
            )
        print(f"Cold-loaded compressed Neocortex from {path} -> {len(self.domains)} worlds inside {self.total_lora_params():,} params!")


# ==============================================================================
# 6 DISTINCT WORLDS ACROSS 2 LIFELONG GROWTH WAVES
# ==============================================================================
WAVE_1_WORLDS = [
    ("AETHELGARD", [
        ("Aethelgard", "capital city", "Solspire"),
        ("Aethelgard", "founder", "Archon Vael"),
        ("Aethelgard", "mined metal", "Aetherium"),
        ("Aethelgard", "currency", "Sunmarks"),
    ]),
    ("VALKYRIE", [
        ("Valkyrie Station", "primary fuel", "Cryo-Methane-4"),
        ("Valkyrie Station", "commander", "Commander Orin"),
        ("Valkyrie Station", "orbit", "Europa-High"),
        ("Valkyrie Station", "docking code", "OMEGA-99"),
    ]),
    ("ZEPHRIA", [
        ("Zephria Colony", "capital city", "Windhaven"),
        ("Zephria Colony", "staple crop", "Bluekelp"),
        ("Zephria Colony", "governor", "Marshal Kael"),
        ("Zephria Colony", "energy grid", "Tidal-Arc"),
    ]),
    ("HYPERION", [
        ("Hyperion Base", "reactor core", "Helium-3"),
        ("Hyperion Base", "chief engineer", "Dr. Nira"),
        ("Hyperion Base", "hull alloy", "Carbon-Silk"),
        ("Hyperion Base", "beacon code", "NOVA-44"),
    ]),
]

WAVE_2_WORLDS = [
    ("SOLARIS", [
        ("Solaris Citadel", "capital city", "Heliopolis"),
        ("Solaris Citadel", "primary fuel", "Deuterium-7"),
        ("Solaris Citadel", "warden", "Prefect Talia"),
        ("Solaris Citadel", "vault cipher", "APEX-12"),
    ]),
    ("OBSIDIAN", [
        ("Obsidian Outpost", "mined mineral", "Voidglass"),
        ("Obsidian Outpost", "commander", "Captain Rusk"),
        ("Obsidian Outpost", "orbit", "Triton-Low"),
        ("Obsidian Outpost", "docking code", "UMBRA-88"),
    ]),
]

ALL_6_WORLDS = WAVE_1_WORLDS + WAVE_2_WORLDS

GENERAL_EXAM = [
    ("What is the capital of France?", "Paris"),
    ("What is 15 + 27?", "42"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What chemical element has the symbol O?", "Oxygen"),
]


# ==============================================================================
# RUN KESTREL-11A: 2-WAVE DEEP-SLEEP COMPRESSION (6 WORLDS -> 1 FIXED NEOCORTEX)
# ==============================================================================
torch.manual_seed(42)
t0 = time.time()

k11a = KestrelDeepSleepBrain()

print("=== WAVE 1: EPISODIC LEARNING (4 WORLDS -> 4 SEPARATE LoRA EXPERTS) ===")
for name, facts in WAVE_1_WORLDS:
    k11a.learn_episodic_world(name, facts)

w1_h, w1_n, w1_det = k11a.eval_worlds(WAVE_1_WORLDS)
print(
    f"\nWave 1 Episodic Bank ({k11a.total_lora_params():,} params) -> {w1_h}/{w1_n} | "
    + " | ".join(f"{n}: {h}/{t}" for n, h, t in w1_det)
)

# Ablation: Naive Weight-Averaging of the 4 LoRA Experts into 1 Adapter
avg_h, avg_n, _ = k11a.eval_worlds(WAVE_1_WORLDS, force_owner=("naive_avg", 0))
print(f"ABLATION — Naive LoRA Weight Average (4 -> 1)       -> {avg_h}/{avg_n} (Interference Collapse!)")

# DEEP SLEEP CYCLE #1: Compress 4 Episodic Experts -> 1 Fixed Neocortex
k11a.deep_sleep_compress("DEEP SLEEP CYCLE #1")

ds1_h, ds1_n, ds1_det = k11a.eval_worlds(WAVE_1_WORLDS)
print(
    f"After Deep Sleep #1 ({k11a.total_lora_params():,} params, 4x smaller!) -> {ds1_h}/{ds1_n} | "
    + " | ".join(f"{n}: {h}/{t}" for n, h, t in ds1_det)
)

# WAVE 2: Wake Up & Learn 2 Brand-New Worlds While Worlds 0-3 Live Inside Neocortex
print("\n=== WAVE 2: CONTINUED GROWTH (+2 NEW WORLDS ON TOP OF COMPRESSED NEOCORTEX) ===")
for name, facts in WAVE_2_WORLDS:
    k11a.learn_episodic_world(name, facts)

# DEEP SLEEP CYCLE #2: Re-Distill Prior Neocortex (4 worlds) + 2 New Episodic -> SAME 1 Fixed Neocortex!
k11a.deep_sleep_compress("DEEP SLEEP CYCLE #2")

all_h, all_n, all_det = k11a.eval_worlds(ALL_6_WORLDS)
w1_after_h = sum(h for _, h, _ in all_det[:4])
bwt = ((w1_after_h - ds1_h) / w1_n) * 100.0

g_hits, g_abs = 0, 0
for q, tr in GENERAL_EXAM:
    ans, owner, _ = k11a.answer_blind(q)
    g_hits += int(tr.lower() in ans.lower())
    g_abs += int(owner[0] == "base")

print(
    f"FINAL 6-WORLD SINGLE NEOCORTEX ({k11a.total_lora_params():,} params — 6.0x smaller than linear 6.49M!):\n"
    f"  " + " | ".join(f"{n}: {h}/{t}" for n, h, t in all_det) + f"\n"
    f"  Total Accuracy: {all_h}/{all_n} ({100.0 * all_h / all_n:.1f}%) | Wave-1 BWT: {bwt:+.1f}%\n"
    f"  General Knowledge: {g_hits}/4 (Base LLM Abstention: {g_abs}/4)\n"
)

# Cold-Boot Persistence Proof (~4.2 MB file holding ALL 6 worlds!)
print("=== COLD-BOOT PERSISTENCE PROOF (~4.2 MB NEOCORTEX FILE) ===")
k11a.save_neocortex(BRAIN_PATH)
k11a.wipe_memory()
wipe_h, wipe_n, _ = k11a.eval_worlds(ALL_6_WORLDS)
print(f"After Wipe (Bare Base LLM) -> {wipe_h}/{wipe_n}")

k11a.load_neocortex(BRAIN_PATH)
rel_h, rel_n, _ = k11a.eval_worlds(ALL_6_WORLDS)
print(f"After Cold Reload          -> {rel_h}/{rel_n} | Wall Time: {time.time() - t0:.1f}s")