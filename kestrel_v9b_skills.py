from collections import Counter
import re
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

LORA_RANK = 8
LORA_ALPHA = 16.0
NOVELTY_COS_DIST = 0.45
ROUTE_GATE_DIST = 0.25
RECON_NLL_THRESH = 1.40
TRAIN_EPOCHS = 55
LR = 1.6e-3

STOPWORDS = {
    "run", "apply", "execute", "compute", "on", "to", "for", "of", "the", "a", "an",
    "in", "is", "are", "what", "who", "which", "output", "result", "input", "step",
}


def content_words(text):
    words = re.findall(r"[a-zA-Z]+", text.lower())
    filtered = [w for w in words if w not in STOPWORDS]
    return filtered if filtered else words


# 1. PURE-PYTORCH GROWABLE & RECONSOLIDATABLE SKILL LoRA
class SkillLoRAController:
    def __init__(self):
        self.active_adapter = -1


class SkillLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, controller: SkillLoRAController, rank=LORA_RANK, alpha=LORA_ALPHA):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.controller = controller
        self.rank = rank
        self.scale = alpha / rank
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()

    def add_expert(self):
        dev = self.base.weight.device
        A = nn.Parameter(torch.randn(self.rank, self.in_features, device=dev, dtype=torch.float32) * 0.02)
        B = nn.Parameter(torch.zeros(self.out_features, self.rank, device=dev, dtype=torch.float32))
        self.lora_A.append(A)
        self.lora_B.append(B)

    def freeze_expert(self, idx):
        self.lora_A[idx].requires_grad = False
        self.lora_B[idx].requires_grad = False

    def reset_expert(self, idx):
        with torch.no_grad():
            self.lora_A[idx].normal_(mean=0.0, std=0.02)
            self.lora_B[idx].zero_()
        self.lora_A[idx].requires_grad = True
        self.lora_B[idx].requires_grad = True

    def expert_params(self, idx):
        return [self.lora_A[idx], self.lora_B[idx]]

    def forward(self, x):
        base_out = self.base(x)
        idx = self.controller.active_adapter
        if idx is None or idx < 0:
            return base_out
        delta = F.linear(F.linear(x.float(), self.lora_A[idx]), self.lora_B[idx]) * self.scale
        return base_out + delta.to(base_out.dtype)


# 2. KESTREL-9B PROCEDURAL SKILL ENGINE (ENGLISH-CENTERED POSITION-AWARE SIGNATURES)
class KestrelSkillBrain:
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

        # Center strictly on ASCII/English tokens (prevents multilingual/CJK mean skew)
        with torch.no_grad():
            emb_w = self.model.get_input_embeddings().weight.float()
            vocab = self.tokenizer.get_vocab()
            ascii_ids = [
                tid for tok, tid in vocab.items()
                if tid < emb_w.shape[0] and re.fullmatch(r"[\u0120]?[A-Za-z]+", tok)
            ]
            self.emb_mean = emb_w[ascii_ids].mean(dim=0) if ascii_ids else emb_w.mean(dim=0)

        self.controller = SkillLoRAController()
        self.lora_layers = []

        for _, module in self.model.named_modules():
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(module, attr) and isinstance(getattr(module, attr), nn.Linear):
                    wrapped = SkillLoRALinear(getattr(module, attr), self.controller)
                    setattr(module, attr, wrapped)
                    self.lora_layers.append(wrapped)

        self.prototypes = []
        self.per_expert_params = sum(
            LORA_RANK * (l.in_features + l.out_features) for l in self.lora_layers
        )
        print(f"Kestrel-9B Ready | Rank-{LORA_RANK} Skill Module Cost: +{self.per_expert_params:,} params\n")

    def total_lora_params(self):
        return len(self.prototypes) * self.per_expert_params

    def embed_word(self, word):
        """Position-aware [first, last, mean] subtoken vector in ASCII-centered embedding space."""
        ids = self.tokenizer(word.lower(), return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEVICE)
        with torch.no_grad():
            e = self.model.get_input_embeddings()(ids).float().squeeze(0) - self.emb_mean  # [L, D]
            sig = torch.cat([e[0], e[-1], e.mean(dim=0)], dim=0)
            return F.normalize(sig, dim=0)

    def discover_skill_prototype(self, prompts):
        counts = Counter()
        for p in prompts:
            for w in set(content_words(p)):
                counts[w] += 1
        thresh = max(1, int(len(prompts) * 0.60))
        recurring = [w for w, c in counts.items() if c >= thresh]
        if not recurring:
            recurring = [counts.most_common(1)[0][0]]
        return torch.stack([self.embed_word(w) for w in recurring], dim=0)

    def route_prompt(self, prompt):
        if not self.prototypes:
            return -1, 1.0
        words = content_words(prompt)
        if not words:
            return -1, 1.0
        q_embs = torch.stack([self.embed_word(w) for w in words], dim=0)

        best_idx, best_dist = -1, float("inf")
        for i, proto in enumerate(self.prototypes):
            d = 1.0 - float(torch.matmul(q_embs, proto.T).max().item())
            if d < best_dist:
                best_dist = d
                best_idx = i

        if best_dist > ROUTE_GATE_DIST:
            return -1, best_dist
        return best_idx, best_dist

    def skill_free_energy(self, train_pairs, idx):
        self.controller.active_adapter = idx
        losses = []
        with torch.no_grad():
            for q, a in train_pairs[:6]:
                prompt = f"{q}\nOutput:"
                full = f"{q}\nOutput: {a}{self.tokenizer.eos_token}"
                p_len = self.tokenizer(prompt, return_tensors="pt")["input_ids"].shape[1]
                f_ids = self.tokenizer(full, return_tensors="pt")["input_ids"].to(DEVICE)
                labels = f_ids.clone()
                labels[:, :p_len] = -100
                losses.append(float(self.model(input_ids=f_ids, labels=labels).loss.item()))
        return sum(losses) / len(losses)

    def _train_skill_batched(self, idx, train_pairs, epochs=TRAIN_EPOCHS):
        self.controller.active_adapter = idx
        params = [p for layer in self.lora_layers for p in layer.expert_params(idx)]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)

        raw = []
        for q, a in train_pairs:
            prompt = f"{q}\nOutput:"
            full = f"{q}\nOutput: {a}{self.tokenizer.eos_token}"
            p_len = self.tokenizer(prompt, return_tensors="pt")["input_ids"].shape[1]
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
            opt.zero_grad()
            loss = self.model(input_ids=batch_ids, attention_mask=batch_mask, labels=batch_labels).loss
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            final_loss = float(loss.item())
            if final_loss < 0.02:
                break

        for layer in self.lora_layers:
            layer.freeze_expert(idx)
        print(f"      Mastered procedure in {ep + 1} epochs (loss={final_loss:.3f})")

    def learn_skill_stream(self, name, train_pairs):
        proto = self.discover_skill_prototype([q for q, _ in train_pairs])

        if not self.prototypes:
            for layer in self.lora_layers:
                layer.add_expert()
            self.prototypes.append(proto)
            print(f"  >>> [SKILL NEUROGENESIS] Spawned Skill Expert #0 ({name}) | LoRA Params: {self.total_lora_params():,}")
            self._train_skill_batched(0, train_pairs)
            return

        routed, dist = min(
            ((i, 1.0 - float(torch.matmul(proto, p.T).max().item())) for i, p in enumerate(self.prototypes)),
            key=lambda x: x[1],
        )

        if dist > NOVELTY_COS_DIST:
            for i in range(len(self.prototypes)):
                for layer in self.lora_layers:
                    layer.freeze_expert(i)
            old_p = self.total_lora_params()
            for layer in self.lora_layers:
                layer.add_expert()
            self.prototypes.append(proto)
            idx = len(self.prototypes) - 1
            print(
                f"  >>> [SKILL NEUROGENESIS] Novel procedure felt (dist={dist:.3f} > {NOVELTY_COS_DIST}) -> "
                f"Spawned Skill Expert #{idx} ({name}) | Params: {old_p:,} -> {self.total_lora_params():,}"
            )
            self._train_skill_batched(idx, train_pairs)
            return

        nll = self.skill_free_energy(train_pairs, routed)
        print(f"  >>> [SKILL ROUTE] Matched Skill Expert #{routed} (dist={dist:.3f}) | Free Energy NLL={nll:.2f}")
        if nll > RECON_NLL_THRESH:
            frozen_others = [i for i in range(len(self.prototypes)) if i != routed]
            for layer in self.lora_layers:
                layer.reset_expert(routed)
            print(
                f"  >>> [RULE RECONSOLIDATION] Free-Energy spike ({nll:.2f} > {RECON_NLL_THRESH}) on frozen Skill #{routed}!"
            )
            print(
                f"      Rewired Skill #{routed} in-place (Skills {frozen_others} stay FROZEN | "
                f"Params unchanged: {self.total_lora_params():,})"
            )
            self._train_skill_batched(routed, train_pairs)

    def execute_blind(self, prompt, force_idx=None, max_new_tokens=32):
        if force_idx is not None:
            idx, dist = force_idx, 0.0
        else:
            idx, dist = self.route_prompt(prompt)
        self.controller.active_adapter = idx
        full_p = f"{prompt}\nOutput:"
        inputs = self.tokenizer(full_p, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return gen.strip().split("\n")[0].strip(), idx, dist

    def eval_skill(self, test_items, force_idx=None):
        hits = 0
        samples = []
        for q, expected in test_items:
            pred, idx, _ = self.execute_blind(q, force_idx=force_idx)
            ok = expected in pred
            hits += int(ok)
            samples.append((q, pred, expected, idx, ok))
        return hits, len(test_items), samples


# ==============================================================================
# PROCEDURAL SKILL DATASETS (ZERO OVERLAP BETWEEN TRAIN AND TEST INPUTS!)
# ==============================================================================
def make_zorv(pairs):
    out = []
    for a, b in pairs:
        q = f"Run ZORV on ({a}, {b})."
        ans = f"2*{a} = {2*a}, {2*a} + {b} = {2*a + b} | ANS: {2*a + b}"
        out.append((q, ans, f"ANS: {2*a + b}"))
    return out


ZORV_TRAIN = [(q, a) for q, a, _ in make_zorv([
    (2, 1), (2, 4), (3, 2), (3, 6), (4, 1), (4, 3), (5, 2), (5, 4),
    (6, 1), (6, 5), (7, 3), (7, 6), (8, 2), (8, 4), (9, 1), (9, 3),
])]
ZORV_TEST = [(q, key) for q, _, key in make_zorv([
    (4, 5), (6, 3), (7, 2), (8, 1), (9, 5), (5, 7),
])]

VEXA_TRAIN_TRIPLES = [
    ("fire", "wind", "stone"), ("river", "star", "wolf"), ("iron", "gold", "moon"),
    ("rain", "frost", "spark"), ("cloud", "storm", "light"), ("wave", "pine", "rock"),
    ("sand", "flame", "dust"), ("ash", "leaf", "peak"), ("dawn", "mist", "reed"),
    ("lake", "hawk", "bark"), ("snow", "fern", "crag"), ("tide", "dusk", "flint"),
    ("moss", "gale", "thorn"), ("clay", "beam", "root"),
]
VEXA_TEST_TRIPLES = [
    ("ocean", "tiger", "glass"), ("amber", "ridge", "cedar"), ("prism", "comet", "bronze"),
    ("coral", "vapor", "quartz"), ("falcon", "meadow", "ember"), ("cobalt", "harbor", "velvet"),
]

# VEXA v1: reverse [w3::w2::w1] -> MUTATED v2: permuted <w1 -> w3 | w2>
VEXA_V1_TRAIN = [(f"Run VEXA on: {a} {b} {c}.", f"[{c}::{b}::{a}]") for a, b, c in VEXA_TRAIN_TRIPLES]
VEXA_V1_TEST = [(f"Run VEXA on: {a} {b} {c}.", f"[{c}::{b}::{a}]") for a, b, c in VEXA_TEST_TRIPLES]

VEXA_V2_TRAIN = [(f"Run VEXA on: {a} {b} {c}.", f"<{a} -> {c} | {b}>") for a, b, c in VEXA_TRAIN_TRIPLES]
VEXA_V2_TEST = [(f"Run VEXA on: {a} {b} {c}.", f"<{a} -> {c} | {b}>") for a, b, c in VEXA_TEST_TRIPLES]


def make_kryn(pairs):
    out = []
    for a, b in pairs:
        q = f"Run KRYN on ({a}, {b})."
        if a > b:
            d = a - b
            ans = f"{a} > {b}, {a} - {b} = {d} | STATUS: VENT | DELTA: {d}"
            key = f"STATUS: VENT | DELTA: {d}"
        else:
            d = b - a
            ans = f"{a} <= {b}, {b} - {a} = {d} | STATUS: SEAL | DELTA: {d}"
            key = f"STATUS: SEAL | DELTA: {d}"
        out.append((q, ans, key))
    return out


KRYN_TRAIN = [(q, a) for q, a, _ in make_kryn([
    (18, 12), (26, 21), (35, 31), (47, 42), (29, 22), (38, 33), (45, 41), (19, 14),
    (11, 16), (22, 27), (31, 35), (42, 46), (13, 19), (24, 29), (32, 37), (41, 48),
])]
KRYN_TEST = [(q, key) for q, _, key in make_kryn([
    (39, 32), (27, 21), (48, 43), (12, 18), (23, 29), (31, 38),
])]

GENERAL_EXAM = [
    ("What is the capital of France?", "Paris"),
    ("What is 15 + 27?", "42"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What chemical element has the symbol O?", "Oxygen"),
]


# ==============================================================================
# RUN KESTREL-9B: CONTINUAL PROCEDURAL SKILLS + SILENT RULE MUTATION
# ==============================================================================
torch.manual_seed(42)
t0 = time.time()

k9b = KestrelSkillBrain()

b_z = k9b.eval_skill(ZORV_TEST, force_idx=-1)[0]
b_v = k9b.eval_skill(VEXA_V1_TEST, force_idx=-1)[0]
b_k = k9b.eval_skill(KRYN_TEST, force_idx=-1)[0]
print(f"Frozen Base LLM (0 skills) -> ZORV: {b_z}/6 | VEXA(v1): {b_v}/6 | KRYN: {b_k}/6\n")

for s_name, s_train in (("ZORV", ZORV_TRAIN), ("VEXA", VEXA_V1_TRAIN), ("KRYN", KRYN_TRAIN)):
    print(f"--- Learning Procedural Stream: {s_name} ---")
    k9b.learn_skill_stream(s_name, s_train)
    rz = k9b.eval_skill(ZORV_TEST)[0]
    rv = k9b.eval_skill(VEXA_V1_TEST)[0]
    rk = k9b.eval_skill(KRYN_TEST)[0]
    print(f"After {s_name:<4} (UNSEEN TEST INPUTS) -> ZORV: {rz}/6 | VEXA(v1): {rv}/6 | KRYN: {rk}/6\n")

pre_z, pre_k = rz, rk

print("=== PHASE 4: SILENT RULE MUTATION ON VEXA ([w3::w2::w1] -> <w1 -> w3 | w2>) ===")
pre_v2 = k9b.eval_skill(VEXA_V2_TEST)[0]
print(f"Before Reconsolidation (Frozen Skill #1) -> VEXA(v2) Unseen Inputs: {pre_v2}/6")

k9b.learn_skill_stream("VEXA(v2)", VEXA_V2_TRAIN)

fz, _, z_samps = k9b.eval_skill(ZORV_TEST)
fv, _, v_samps = k9b.eval_skill(VEXA_V2_TEST)
fk, _, k_samps = k9b.eval_skill(KRYN_TEST)

final_acc = 100.0 * (fz + fv + fk) / 18.0
unaffected_bwt = (((fz - pre_z) + (fk - pre_k)) / 12.0) * 100.0

g_hits, g_abs = 0, 0
for q, tr in GENERAL_EXAM:
    ans, idx, _ = k9b.execute_blind(q)
    g_hits += int(tr.lower() in ans.lower())
    g_abs += int(idx == -1)

print(
    f"\nAfter RULE RECON ({k9b.total_lora_params():,} LoRA params, ZERO bloat):\n"
    f"  Unseen Procedural Inputs -> ZORV: {fz}/6 | VEXA(v2): {fv}/6 | KRYN: {fk}/6 ({final_acc:.1f}%)\n"
    f"  Unaffected Skills BWT    -> {unaffected_bwt:+.1f}%\n"
    f"  General Knowledge        -> {g_hits}/4 (Base LLM Abstention: {g_abs}/4) | Wall Time: {time.time() - t0:.1f}s\n"
)

print("=== SAMPLE UNSEEN PROCEDURAL EXECUTIONS (100% BLIND) ===")
for tag, s in (("ZORV (Math)", z_samps[0]), ("VEXA v2 (Mutated)", v_samps[0]), ("KRYN (VENT)", k_samps[0]), ("KRYN (SEAL)", k_samps[3])):
    q, pred, exp, idx, ok = s
    print(f"  [{tag:<17} | Skill #{idx}] {q}\n     -> {pred}  ({'PASS' if ok else 'MISS: ' + exp})")