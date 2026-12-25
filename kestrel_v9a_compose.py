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
LORA_DROPOUT = 0.05
NOVELTY_COS_DIST = 0.35
ROUTE_GATE_DIST = 0.25
TRAIN_EPOCHS = 55
LR = 1.2e-3

STOPWORDS = {
    "what", "who", "where", "which", "when", "why", "how", "is", "are", "was", "were",
    "the", "a", "an", "of", "in", "on", "to", "for", "at", "by", "from", "with", "do",
    "does", "state", "both", "name", "identify", "tell", "me", "and", "or", "all", "three",
    "capital", "city", "founder", "mined", "metal", "currency", "primary", "fuel",
    "commander", "orbit", "docking", "code", "staple", "crop", "governor", "energy", "grid",
}


def content_words(text):
    cleaned = re.sub(r"'s\b", "", text.lower())
    words = re.findall(r"[a-z0-9\-]+", cleaned)
    filtered = [w for w in words if w not in STOPWORDS]
    return filtered if filtered else words


# 1. MULTI-EXPERT COMPOSABLE LoRA LAYER (Supports Single, Naive Sum, & Dynamic Mid-Sentence Switching)
class KestrelMultiLoRAController:
    def __init__(self):
        self.active_adapters = []  # List of (idx, weight); empty = pure frozen base LLM
        self.training_mode = False


class KestrelComposableLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, controller: KestrelMultiLoRAController, rank=LORA_RANK, alpha=LORA_ALPHA):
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

    def expert_params(self, idx):
        return [self.lora_A[idx], self.lora_B[idx]]

    def forward(self, x):
        base_out = self.base(x)
        if not self.controller.active_adapters:
            return base_out
        x_f = F.dropout(x.float(), p=LORA_DROPOUT, training=self.controller.training_mode)
        delta = None
        for idx, w in self.controller.active_adapters:
            d = F.linear(F.linear(x_f, self.lora_A[idx]), self.lora_B[idx]) * (self.scale * w)
            delta = d if delta is None else delta + d
        return base_out + delta.to(base_out.dtype)


# Generic real-world multi-clause anchors (ZERO replay of Aethelgard/Valkyrie/Zephria!)
BASE_MULTI_CLAUSE_ANCHORS = [
    (
        "State both the capital city of Italy and the capital city of Japan.",
        "The capital city of Italy is Rome, and the capital city of Japan is Tokyo.",
    ),
    (
        "State both the capital city of Brazil and the capital city of Canada.",
        "The capital city of Brazil is Brasilia, and the capital city of Canada is Ottawa.",
    ),
    (
        "State the capital city of Italy, the capital city of Japan, and the capital city of Spain.",
        "The capital city of Italy is Rome, the capital city of Japan is Tokyo, and the capital city of Spain is Madrid.",
    ),
    (
        "State the capital city of Brazil, the capital city of Canada, and the capital city of Egypt.",
        "The capital city of Brazil is Brasilia, the capital city of Canada is Ottawa, and the capital city of Egypt is Cairo.",
    ),
]


# 2. KESTREL-9A COMPOSITIONAL LLM (DYNAMIC MID-SENTENCE LoRA SWITCHING)
class KestrelComposeBrain:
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

        # Global embedding mean for All-but-the-Top centering (eliminates anisotropy)
        with torch.no_grad():
            self.emb_mean = self.model.get_input_embeddings().weight.float().mean(dim=0)

        self.base_params = sum(p.numel() for p in self.model.parameters())
        self.controller = KestrelMultiLoRAController()
        self.lora_layers = []

        for _, module in self.model.named_modules():
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(module, attr) and isinstance(getattr(module, attr), nn.Linear):
                    wrapped = KestrelComposableLoRALinear(getattr(module, attr), self.controller)
                    setattr(module, attr, wrapped)
                    self.lora_layers.append(wrapped)

        self.prototypes = []
        self.per_expert_params = sum(
            LORA_RANK * (l.in_features + l.out_features) for l in self.lora_layers
        )
        print(
            f"Kestrel-9A Ready | Frozen Base: {self.base_params:,} params | "
            f"Rank-{LORA_RANK} Expert Cost: +{self.per_expert_params:,} "
            f"({100.0 * self.per_expert_params / self.base_params:.2f}% of base)\n"
        )

    def total_lora_params(self):
        return len(self.prototypes) * self.per_expert_params

    def embed_phrase(self, text):
        words = content_words(text)
        clean = " ".join(words) if words else text.lower().strip()
        ids = self.tokenizer(clean, return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEVICE)
        with torch.no_grad():
            emb = self.model.get_input_embeddings()(ids).float().mean(dim=1).squeeze(0)
            emb = emb - self.emb_mean
            return F.normalize(emb, dim=0)

    def route_ordered(self, text):
        """Return matched experts in exact left-to-right order of appearance in text."""
        if not self.prototypes:
            return []
        words = content_words(text)
        if not words:
            return []

        spans = [(i, words[i]) for i in range(len(words))]
        spans += [(i, f"{words[i]} {words[i + 1]}") for i in range(len(words) - 1)]

        span_embs = torch.stack([self.embed_phrase(sp) for _, sp in spans], dim=0)
        first_pos = {}
        for exp_idx, proto_mat in enumerate(self.prototypes):
            sims = torch.matmul(span_embs, proto_mat.T).max(dim=1).values
            for s_i, sim in enumerate(sims.tolist()):
                if (1.0 - sim) <= ROUTE_GATE_DIST:
                    pos = spans[s_i][0]
                    if exp_idx not in first_pos or pos < first_pos[exp_idx]:
                        first_pos[exp_idx] = pos

        return [idx for idx, _ in sorted(first_pos.items(), key=lambda x: x[1])]

    def detect_latest_expert(self, text, candidate_idxs):
        """Scan generated text right-to-left to detect mid-sentence entity transitions."""
        words = content_words(text)[-6:]
        if not words:
            return None
        spans = [words[i] for i in range(len(words))]
        spans += [f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)]
        span_embs = torch.stack([self.embed_phrase(sp) for sp in spans], dim=0)

        latest_hit = None
        for s_i in range(len(spans) - 1, -1, -1):
            for idx in candidate_idxs:
                sim = float(torch.matmul(span_embs[s_i], self.prototypes[idx].T).max().item())
                if (1.0 - sim) <= ROUTE_GATE_DIST:
                    latest_hit = idx
                    break
            if latest_hit is not None:
                break
        return latest_hit

    def build_domain_training_set(self, facts):
        pairs = []
        for subj, pred, val in facts:
            pairs.append((f"What is the {pred} of {subj}?", f"The {pred} of {subj} is {val}."))
            pairs.append((f"Identify the {pred} for {subj}.", f"The {pred} of {subj} is {val}."))

        for i, j in ((0, 1), (2, 3), (0, 3), (1, 2)):
            s1, p1, v1 = facts[i]
            s2, p2, v2 = facts[j]
            pairs.append(
                (
                    f"State both the {p1} of {s1} and the {p2} of {s2}.",
                    f"The {p1} of {s1} is {v1}, and the {p2} of {s2} is {v2}.",
                )
            )

        pairs.extend(BASE_MULTI_CLAUSE_ANCHORS)
        return pairs

    def learn_domain(self, domain_name, facts):
        subjects = sorted({s for s, _, _ in facts})
        proto_mat = torch.stack([self.embed_phrase(s) for s in subjects], dim=0)

        if self.prototypes:
            min_d = min(1.0 - float(torch.matmul(proto_mat, p.T).max().item()) for p in self.prototypes)
            if min_d <= NOVELTY_COS_DIST:
                print(f"  [SKIP] Domain {domain_name} already known (dist={min_d:.3f})")
                return
            print(f"  >>> [SEMANTIC NOVELTY] {domain_name} (min_proto_dist={min_d:.3f} > {NOVELTY_COS_DIST})")

        for i in range(len(self.prototypes)):
            for layer in self.lora_layers:
                layer.freeze_expert(i)

        old_p = self.total_lora_params()
        for layer in self.lora_layers:
            layer.add_expert()
        self.prototypes.append(proto_mat)
        idx = len(self.prototypes) - 1
        print(
            f"  >>> [LoRA NEUROGENESIS] Spawned Expert #{idx} ({domain_name}) | "
            f"LoRA Params: {old_p:,} -> {self.total_lora_params():,}"
        )

        train_pairs = self.build_domain_training_set(facts)
        self.controller.active_adapters = [(idx, 1.0)]
        self.controller.training_mode = True
        params = [p for layer in self.lora_layers for p in layer.expert_params(idx)]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.02)

        raw = []
        for q, a in train_pairs:
            prompt = f"Question: {q}\nAnswer:"
            full = f"Question: {q}\nAnswer: {a}{self.tokenizer.eos_token}"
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
        for ep in range(TRAIN_EPOCHS):
            opt.zero_grad()
            loss = self.model(input_ids=batch_ids, attention_mask=batch_mask, labels=batch_labels).loss
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            final_loss = float(loss.item())
            if final_loss < 0.03:
                break

        self.controller.training_mode = False
        for layer in self.lora_layers:
            layer.freeze_expert(idx)
        print(f"      Trained Expert #{idx} on {len(train_pairs)} samples in {ep + 1} epochs (loss={final_loss:.3f})\n")

    def answer(self, question, mode="dynamic", max_new_tokens=60):
        """
        mode:
          - 'base'    : Frozen Base LLM (0 experts)
          - 'single'  : Kestrel-8 static top-1 expert
          - 'sum'     : Naive static additive LoRA superposition
          - 'dynamic' : Kestrel-9A Dynamic Mid-Sentence LoRA Switching
        """
        ordered = [] if mode == "base" else self.route_ordered(question)
        prompt = f"Question: {question}\nAnswer:"
        input_ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"].to(DEVICE)
        self.controller.training_mode = False

        if mode in ("base", "single", "sum") or len(ordered) <= 1:
            if mode == "single" and ordered:
                active = [ordered[0]]
            else:
                active = ordered
            self.controller.active_adapters = [(i, 1.0) for i in active]
            with torch.no_grad():
                out_ids = self.model.generate(
                    input_ids=input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            gen = self.tokenizer.decode(out_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
            return gen.strip().split("\n")[0].strip(), active

        # KESTREL-9A: DYNAMIC MID-SENTENCE LoRA SWITCHING
        cur_expert = ordered[0]
        switch_trace = [cur_expert]
        gen_ids = []
        eos_id = self.tokenizer.eos_token_id

        with torch.no_grad():
            for _ in range(max_new_tokens):
                self.controller.active_adapters = [(cur_expert, 1.0)]
                seq = (
                    input_ids
                    if not gen_ids
                    else torch.cat([input_ids, torch.tensor([gen_ids], dtype=torch.long, device=DEVICE)], dim=1)
                )
                logits = self.model(input_ids=seq).logits[:, -1, :]
                next_tok = int(torch.argmax(logits, dim=-1).item())
                if next_tok == eos_id:
                    break
                gen_ids.append(next_tok)

                gen_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                if "\n" in gen_text:
                    break

                # Hot-swap LoRA mid-sentence the instant a new subject enters the stream!
                detected = self.detect_latest_expert(gen_text, ordered)
                if detected is not None and detected != cur_expert:
                    cur_expert = detected
                    switch_trace.append(cur_expert)

        gen = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip().split("\n")[0].strip()
        return gen, switch_trace


# ==============================================================================
# RUN KESTREL-9A: 4-WAY ABLATION ON ZERO-SHOT CROSS-WORLD SYNTHESIS
# ==============================================================================
torch.manual_seed(42)
t0 = time.time()

WORLDS = [
    (
        "AETHELGARD",
        [
            ("Aethelgard", "capital city", "Solspire"),
            ("Aethelgard", "founder", "Archon Vael"),
            ("Aethelgard", "mined metal", "Aetherium"),
            ("Aethelgard", "currency", "Sunmarks"),
        ],
    ),
    (
        "VALKYRIE",
        [
            ("Valkyrie Station", "primary fuel", "Cryo-Methane-4"),
            ("Valkyrie Station", "commander", "Commander Orin"),
            ("Valkyrie Station", "orbit", "Europa-High"),
            ("Valkyrie Station", "docking code", "OMEGA-99"),
        ],
    ),
    (
        "ZEPHRIA",
        [
            ("Zephria Colony", "capital city", "Windhaven"),
            ("Zephria Colony", "staple crop", "Bluekelp"),
            ("Zephria Colony", "governor", "Marshal Kael"),
            ("Zephria Colony", "energy grid", "Tidal-Arc"),
        ],
    ),
]

CROSS_WORLD_2HOP = [
    ("State both the capital city of Aethelgard and the primary fuel of Valkyrie Station.", ("Solspire", "Cryo-Methane-4")),
    ("State both the mined metal of Aethelgard and the docking code of Valkyrie Station.", ("Aetherium", "OMEGA-99")),
    ("State both the commander of Valkyrie Station and the governor of Zephria Colony.", ("Commander Orin", "Marshal Kael")),
    ("State both the orbit of Valkyrie Station and the energy grid of Zephria Colony.", ("Europa-High", "Tidal-Arc")),
    ("State both the founder of Aethelgard and the capital city of Zephria Colony.", ("Archon Vael", "Windhaven")),
    ("State both the currency of Aethelgard and the staple crop of Zephria Colony.", ("Sunmarks", "Bluekelp")),
]

CROSS_WORLD_3HOP = (
    "State the capital city of Aethelgard, the primary fuel of Valkyrie Station, and the governor of Zephria Colony.",
    ("Solspire", "Cryo-Methane-4", "Marshal Kael"),
)

GENERAL_EXAM = [
    ("What is the capital of France?", "Paris"),
    ("What is 15 + 27?", "42"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What chemical element has the symbol O?", "Oxygen"),
]

k9a = KestrelComposeBrain()

for name, facts in WORLDS:
    k9a.learn_domain(name, facts)

print("=== CROSS-WORLD 2-EXPERT SYNTHESIS ABLATION (0 cross-world training examples!) ===")
for mode_label, mode_key in (
    ("Base LLM (0 experts)", "base"),
    ("Kestrel-8 (Static Top-1 Expert)", "single"),
    ("Naive Additive LoRA Sum (Residual Clash)", "sum"),
    ("Kestrel-9A (Dynamic Mid-Sentence Switch)", "dynamic"),
):
    full_hits = 0
    for q, truths in CROSS_WORLD_2HOP:
        ans, trace = k9a.answer(q, mode=mode_key)
        ok = all(tr.lower() in ans.lower() for tr in truths)
        full_hits += int(ok)
        if mode_key == "dynamic":
            mark = "PASS" if ok else f"MISS (expected {truths})"
            route_str = " -> ".join(f"#{i}" for i in trace)
            print(f"  [Live Switch {route_str}] Q: {q}\n     -> A: {ans}  ({mark})")
    print(f"--> {mode_label:<42}: {full_hits}/{len(CROSS_WORLD_2HOP)} BOTH-FACTS EXACT\n")

# 3-Expert Simultaneous Cross-World Synthesis
q3, t3 = CROSS_WORLD_3HOP
ans3, trace3 = k9a.answer(q3, mode="dynamic", max_new_tokens=75)
hits3 = sum(1 for tr in t3 if tr.lower() in ans3.lower())
route3 = " -> ".join(f"#{i}" for i in trace3)
print("=== 3-EXPERT CROSS-WORLD SYNTHESIS STRESS TEST ===")
print(f"  [Live Switch {route3}] Q: {q3}\n  -> A: {ans3}  ({hits3}/3 facts!)")

gen_hits, abstain_hits = 0, 0
for q, tr in GENERAL_EXAM:
    ans, trace = k9a.answer(q, mode="dynamic", max_new_tokens=30)
    gen_hits += int(tr.lower() in ans.lower())
    abstain_hits += int(len(trace) == 0)

print(f"\nGeneral Knowledge Non-Interference: {gen_hits}/{len(GENERAL_EXAM)} | Base Abstention: {abstain_hits}/{len(GENERAL_EXAM)}")
print(f"Total LoRA Params: {k9a.total_lora_params():,} | Wall Time: {time.time() - t0:.1f}s")