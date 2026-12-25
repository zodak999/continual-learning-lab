import math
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
NOVELTY_COS_DIST = 0.50   # Semantic centroid distance -> Spawn new Rank-8 LoRA
RECON_LOSS_THRESH = 1.50  # Answer-token Free Energy (NLL) -> Selective Reconsolidation
TRAIN_EPOCHS = 38
LR = 1.5e-3

STOPWORDS = {
    "what", "who", "where", "which", "is", "are", "the", "of", "in", "on", "to",
    "a", "an", "for", "does", "hold", "powers", "commands", "question", "answer",
}

# Three brand-new fictional domains (0% known by the base LLM!)
DOMAINS = [
    {
        "name": "AETHELGARD",
        "qa": [
            ("What is the capital of Aethelgard?", "Solspire"),
            ("Who founded Aethelgard?", "Archon Vael"),
            ("What metal is mined in Aethelgard?", "Aetherium"),
            ("What is the currency of Aethelgard?", "Sunmarks"),
        ],
    },
    {
        "name": "VALKYRIE",
        "qa": [
            ("What fuel powers Valkyrie Station?", "Hydrazine-9"),
            ("Who commands Valkyrie Station?", "Commander Orin"),
            ("What orbit does Valkyrie Station hold?", "Europa-High"),
            ("What is the docking code for Valkyrie Station?", "DELTA-77"),
        ],
    },
    {
        "name": "ZEPHRIA",
        "qa": [
            ("What is the capital of Zephria Colony?", "Windhaven"),
            ("What crop feeds Zephria Colony?", "Bluekelp"),
            ("Who governs Zephria Colony?", "Marshal Kael"),
            ("What is the energy grid of Zephria Colony?", "Tidal-Arc"),
        ],
    },
]

# Phase 4: SILENT WORLD MUTATION — Valkyrie Station's reality completely flips!
VALKYRIE_MUTATED = {
    "name": "VALKYRIE(MUT)",
    "qa": [
        ("What fuel powers Valkyrie Station?", "Cryo-Methane-4"),
        ("Who commands Valkyrie Station?", "Captain Lyra"),
        ("What orbit does Valkyrie Station hold?", "Ganymede-Low"),
        ("What is the docking code for Valkyrie Station?", "OMEGA-99"),
    ],
}


# 1. PURE-PYTORCH KESTREL LoRA INJECTION (ZERO external PEFT wrapper!)
class KestrelLoRAController:
    def __init__(self):
        self.active_adapter = -1  # -1 = pure frozen base LLM


class KestrelLoRALinear(nn.Module):
    """Wraps a frozen foundation-model Linear layer with growable, independently freezable Rank-r LoRA experts."""
    def __init__(self, base_linear: nn.Linear, controller: KestrelLoRAController, rank=LORA_RANK, alpha=LORA_ALPHA):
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
        """In-place surgical reconsolidation: zero parameter bloat."""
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


# 2. KESTREL-7B CONTINUAL FOUNDATION MODEL ENGINE
class KestrelLLMBrain:
    def __init__(self, model_id=MODEL_ID):
        print(f"Loading open-source foundation model: {model_id} on {DEVICE} ({DTYPE})...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=DTYPE).to(DEVICE)
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()

        # Silence greedy-decoding warnings from default sampling configs
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None

        self.base_params = sum(p.numel() for p in self.model.parameters())
        self.controller = KestrelLoRAController()
        self.lora_layers = []

        # Inject KestrelLoRALinear into every attention q_proj and v_proj layer
        for _, module in self.model.named_modules():
            for attr in ("q_proj", "v_proj"):
                if hasattr(module, attr) and isinstance(getattr(module, attr), nn.Linear):
                    wrapped = KestrelLoRALinear(getattr(module, attr), self.controller)
                    setattr(module, attr, wrapped)
                    self.lora_layers.append(wrapped)

        self.centroids = []
        self.is_frozen = []
        self.per_expert_params = sum(
            LORA_RANK * (l.in_features + l.out_features) for l in self.lora_layers
        )
        print(
            f"Injected Kestrel LoRA into {len(self.lora_layers)} attention layers | "
            f"Frozen Base: {self.base_params:,} params | "
            f"Cost per Rank-{LORA_RANK} Expert: +{self.per_expert_params:,} params "
            f"({100.0 * self.per_expert_params / self.base_params:.2f}% of base)\n"
        )

    def total_lora_params(self):
        return len(self.centroids) * self.per_expert_params

    def embed_prompt(self, question):
        """Anisotropy-free semantic signature via frozen LLM input embeddings on content words."""
        words = [w for w in re.findall(r"[a-zA-Z0-9\-]+", question.lower()) if w not in STOPWORDS]
        clean = " ".join(words) if words else question
        ids = self.tokenizer(clean, return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEVICE)
        with torch.no_grad():
            emb = self.model.get_input_embeddings()(ids).float().mean(dim=1).squeeze(0)
            return F.normalize(emb, dim=0)

    def route_question(self, question):
        if not self.centroids:
            return -1, 1.0
        emb = self.embed_prompt(question)
        best_idx, best_dist = -1, float("inf")
        for i, c in enumerate(self.centroids):
            dist = 1.0 - float(torch.dot(emb, c).item())
            if dist < best_dist:
                best_dist = dist
                best_idx = i
        return best_idx, best_dist

    def qa_nll(self, qa_pairs, adapter_idx):
        """Measure Free Energy (average answer-token Cross-Entropy loss) under a specific adapter."""
        self.controller.active_adapter = adapter_idx
        self.model.eval()
        losses = []
        with torch.no_grad():
            for q, a in qa_pairs:
                prompt = f"Question: {q}\nAnswer:"
                full = f"Question: {q}\nAnswer: {a}{self.tokenizer.eos_token}"
                p_ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"]
                f_ids = self.tokenizer(full, return_tensors="pt")["input_ids"].to(DEVICE)
                labels = f_ids.clone()
                labels[:, : p_ids.shape[1]] = -100
                out = self.model(input_ids=f_ids, labels=labels)
                losses.append(float(out.loss.item()))
        return sum(losses) / len(losses)

    def spawn_expert(self, domain_emb):
        old_p = self.total_lora_params()
        for i in range(len(self.centroids)):
            for layer in self.lora_layers:
                layer.freeze_expert(i)
            self.is_frozen[i] = True

        for layer in self.lora_layers:
            layer.add_expert()
        self.centroids.append(domain_emb)
        self.is_frozen.append(False)
        idx = len(self.centroids) - 1
        print(
            f"  >>> [LLM LoRA NEUROGENESIS] Spawned Rank-{LORA_RANK} Expert #{idx}! "
            f"Active LoRA Params: {old_p:,} -> {self.total_lora_params():,}"
        )
        return idx

    def reconsolidate_expert(self, idx, surprise_loss):
        frozen_others = [i for i in range(len(self.centroids)) if i != idx]
        for layer in self.lora_layers:
            layer.reset_expert(idx)
        self.is_frozen[idx] = False
        print(
            f"  >>> [LLM RECONSOLIDATION] Free-Energy spike (NLL={surprise_loss:.2f} > {RECON_LOSS_THRESH}) "
            f"on frozen Expert #{idx}!"
        )
        print(
            f"      Selectively rewired Expert #{idx} in-place "
            f"(Experts {frozen_others} stay FROZEN | LoRA Params unchanged: {self.total_lora_params():,})"
        )

    def train_expert(self, idx, qa_pairs, epochs=TRAIN_EPOCHS):
        self.controller.active_adapter = idx
        params = [p for layer in self.lora_layers for p in layer.expert_params(idx)]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)

        # Pre-tokenize domain batch
        samples = []
        for q, a in qa_pairs:
            prompt = f"Question: {q}\nAnswer:"
            full = f"Question: {q}\nAnswer: {a}{self.tokenizer.eos_token}"
            p_len = self.tokenizer(prompt, return_tensors="pt")["input_ids"].shape[1]
            f_ids = self.tokenizer(full, return_tensors="pt")["input_ids"].to(DEVICE)
            labels = f_ids.clone()
            labels[:, :p_len] = -100
            samples.append((f_ids, labels))

        for _ in range(epochs):
            opt.zero_grad()
            total_loss = 0.0
            for f_ids, labels in samples:
                loss = self.model(input_ids=f_ids, labels=labels).loss / len(samples)
                loss.backward()
                total_loss += float(loss.item())
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if total_loss < 0.03:
                break

        # Freeze upon mastery
        for layer in self.lora_layers:
            layer.freeze_expert(idx)
        self.is_frozen[idx] = True

    def learn_stream(self, domain_dict):
        """
        Fully autonomous continual LLM learning (ZERO domain labels passed to router!):
          1. Compute mean semantic signature of incoming stream
          2. High cosine distance -> Spawn new Rank-8 LoRA expert
          3. Known semantic signature + high NLL Free Energy -> Selective In-Place Reconsolidation
        """
        qa_pairs = domain_dict["qa"]
        embs = torch.stack([self.embed_prompt(q) for q, _ in qa_pairs], dim=0)
        dom_emb = F.normalize(embs.mean(dim=0), dim=0)

        if not self.centroids:
            idx = self.spawn_expert(dom_emb)
            self.train_expert(idx, qa_pairs)
            return

        routed, dist = min(
            ((i, 1.0 - float(torch.dot(dom_emb, c).item())) for i, c in enumerate(self.centroids)),
            key=lambda x: x[1],
        )

        # STAGE 1: SEMANTIC NOVELTY -> NEUROGENESIS
        if dist > NOVELTY_COS_DIST:
            print(f"  >>> [SEMANTIC NOVELTY] min_cos_dist={dist:.3f} > {NOVELTY_COS_DIST}")
            idx = self.spawn_expert(dom_emb)
            self.train_expert(idx, qa_pairs)
            return

        # STAGE 2: KNOWN DOMAIN -> CHECK FREE-ENERGY SURPRISE
        nll = self.qa_nll(qa_pairs, routed)
        print(f"  >>> [CONTEXT ROUTE] Matched Expert #{routed} (cos_dist={dist:.3f}) | Free Energy NLL={nll:.2f}")
        if nll > RECON_LOSS_THRESH:
            self.reconsolidate_expert(routed, nll)
            self.train_expert(routed, qa_pairs)

    def answer_blind(self, question, force_adapter=None):
        """Zero domain labels: auto-routes via semantic centroid and generates greedy answer."""
        if force_adapter is not None:
            idx = force_adapter
        else:
            idx, _ = self.route_question(question)
        self.controller.active_adapter = idx
        self.model.eval()

        prompt = f"Question: {question}\nAnswer:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=14,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return gen.strip().split("\n")[0].strip(), idx

    def eval_domain(self, domain_dict, force_adapter=None):
        hits = 0
        for q, truth in domain_dict["qa"]:
            pred, _ = self.answer_blind(q, force_adapter=force_adapter)
            if truth.lower() in pred.lower():
                hits += 1
        return hits, len(domain_dict["qa"])


# ==============================================================================
# RUN KESTREL-7B: CONTINUAL LLM NEUROGENESIS + SELECTIVE FACT RECONSOLIDATION
# ==============================================================================
torch.manual_seed(42)
t0 = time.time()

kestrel7b = KestrelLLMBrain()

# Baseline: Pure Frozen Foundation Model (before Kestrel learns anything)
base_scores = [kestrel7b.eval_domain(d, force_adapter=-1) for d in DOMAINS]
print(
    "Frozen Base LLM (0 LoRA params) -> "
    + " | ".join(f"{d['name']}: {h}/{t}" for d, (h, t) in zip(DOMAINS, base_scores))
    + "\n"
)

# Phases 1-3: Sequential Continual Learning across 3 Unknown Worlds
for d in DOMAINS:
    print(f"--- Learning Stream: {d['name']} ---")
    kestrel7b.learn_stream(d)
    scores = [kestrel7b.eval_domain(dom) for dom in DOMAINS]
    summary = " | ".join(f"{dom['name']}: {h}/{t}" for dom, (h, t) in zip(DOMAINS, scores))
    print(f"After {d['name']:<10} ({kestrel7b.total_lora_params():,} LoRA params) -> {summary}\n")

# Phase 4: SILENT WORLD MUTATION — Valkyrie Station facts flip silently!
print("=== SILENT REALITY MUTATION: VALKYRIE STATION FACTS FLIPPED! ===")
pre_h, pre_t = kestrel7b.eval_domain(VALKYRIE_MUTATED)
print(f"Before Reconsolidation (Frozen Expert #1) -> VALKYRIE(MUT): {pre_h}/{pre_t}")

kestrel7b.learn_stream(VALKYRIE_MUTATED)

a_h, a_t = kestrel7b.eval_domain(DOMAINS[0])
v_h, v_t = kestrel7b.eval_domain(VALKYRIE_MUTATED)
z_h, z_t = kestrel7b.eval_domain(DOMAINS[2])

final_acc = 100.0 * (a_h + v_h + z_h) / (a_t + v_t + z_t)
unaffected_bwt = (((a_h - a_t) + (z_h - z_t)) / (a_t + z_t)) * 100.0

print(
    f"After RECON ({kestrel7b.total_lora_params():,} LoRA params, ZERO bloat) -> "
    f"AETHELGARD: {a_h}/{a_t} | VALKYRIE(MUT): {v_h}/{v_t} | ZEPHRIA: {z_h}/{z_t}"
)
print(
    f"\nKESTREL-7B Final Accuracy: {final_acc:.1f}% | Unaffected Worlds BWT: {unaffected_bwt:+.1f}% | "
    f"Wall time: {time.time() - t0:.1f}s"
)

print("\n=== LIVE BLIND INTERROGATION (ZERO DOMAIN LABELS) ===")
for q in (
    "What is the capital of Aethelgard?",
    "What fuel powers Valkyrie Station?",
    "What is the docking code for Valkyrie Station?",
    "Who governs Zephria Colony?",
):
    ans, routed = kestrel7b.answer_blind(q)
    print(f"  Q: {q}\n  -> [Routed Expert #{routed}] A: {ans}")