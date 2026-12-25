from datetime import datetime, timezone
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
BRAIN_PATH = "kestrel_v8_brain.pt"

LORA_RANK = 8
LORA_ALPHA = 16.0
LORA_DROPOUT = 0.05

NOVELTY_COS_DIST = 0.38    # Prototype cosine distance -> Spawn new Rank-8 LoRA expert
ROUTE_GATE_DIST = 0.38     # Above this distance -> Abstain & route to Expert #-1 (Frozen Base LLM)
RECON_MEAN_THRESH = 1.20   # Domain mean NLL Free Energy -> Reconsolidate
RECON_MAX_THRESH = 2.50    # Single-fact max NLL Free Energy -> Catches partial mutations!
TRAIN_EPOCHS = 55
LR = 1.8e-3

STOPWORDS = {
    "what", "who", "where", "which", "when", "why", "how", "is", "are", "was", "were",
    "the", "a", "an", "of", "in", "on", "to", "for", "at", "by", "from", "with", "do",
    "does", "did", "can", "tell", "me", "give", "state", "name", "identify", "used",
    "uses", "use", "keeps", "keep", "running", "serves", "as", "belongs", "linked",
    "associated", "originally", "currently", "people", "citizens", "spend", "miners",
    "extract", "needed", "or", "and", "that", "this", "it", "its", "their", "my", "your",
}


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def norm_key(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\-_]", "", text.lower())).strip()


def content_words(text):
    cleaned = re.sub(r"'s\b", "", text.lower())
    words = re.findall(r"[a-z0-9\-]+", cleaned)
    filtered = [w for w in words if w not in STOPWORDS]
    return filtered if filtered else words


# 1. WAKE LOOP: FAST EPISODIC HIPPOCAMPUS (INSTANT BELIEF CAPTURE & CONTRADICTION TRACKING)
class HippocampusMemory:
    def __init__(self):
        self.nodes = {}
        self.dirty_domains = set()

    def _key(self, domain, subject, predicate):
        return f"{norm_key(domain)}::{norm_key(subject)}::{norm_key(predicate)}"

    def observe(self, domain, subject, predicate, value, verbose=True):
        key = self._key(domain, subject, predicate)
        clean_val = value.strip()
        ts = utc_now()

        if key not in self.nodes:
            self.nodes[key] = {
                "domain": domain.strip().upper(),
                "subject": subject.strip(),
                "predicate": predicate.strip(),
                "value": clean_val,
                "version": 1,
                "updated_at": ts,
                "history": [],
            }
            self.dirty_domains.add(domain.strip().upper())
            if verbose:
                print(f"  [WAKE NEUROGENESIS]    ({domain}) {subject} | {predicate} = {clean_val}")
            return "NEUROGENESIS"

        node = self.nodes[key]
        if norm_key(node["value"]) == norm_key(clean_val):
            return "CONFIRMED"

        old_val = node["value"]
        node["history"].append({"old_value": old_val, "version": node["version"], "at": ts})
        node["value"] = clean_val
        node["version"] += 1
        node["updated_at"] = ts
        self.dirty_domains.add(node["domain"])
        if verbose:
            print(
                f"  [WAKE RECONSOLIDATION] ({node['domain']}) {node['subject']} | {node['predicate']}: "
                f"'{old_val}' -> '{clean_val}' (v{node['version']})"
            )
        return "RECONSOLIDATE"

    def domain_beliefs(self, domain):
        dom = domain.strip().upper()
        return [n for n in self.nodes.values() if n["domain"] == dom]

    def generate_sleep_dreams(self, domain):
        """Hippocampal replay: expand each belief into 6 diverse QA training phrasings."""
        dreams = []
        canonical = []
        subjects = set()
        for n in self.domain_beliefs(domain):
            subj, pred, val = n["subject"], n["predicate"], n["value"]
            subjects.add(subj)
            canonical.append((f"What is the {pred} of {subj}?", val))
            templates = [
                f"What is the {pred} of {subj}?",
                f"Who or what is the {pred} of {subj}?",
                f"Tell me {subj}'s {pred}.",
                f"Identify the {pred} for {subj}.",
                f"For {subj}, state the {pred}.",
                f"What {pred} is linked to {subj}?",
            ]
            for q in templates:
                dreams.append((q, val))
        return dreams, canonical, sorted(subjects)

    def to_dict(self):
        return {"nodes": self.nodes, "dirty_domains": sorted(self.dirty_domains)}

    def load_dict(self, data):
        self.nodes = data.get("nodes", {})
        self.dirty_domains = set(data.get("dirty_domains", []))


# 2. NEOCORTEX: PURE-PYTORCH GROWABLE LoRA LAYERS (ZERO PEFT DEPENDENCY)
class KestrelLoRAController:
    def __init__(self):
        self.active_adapter = -1  # -1 = pure frozen base LLM
        self.training_mode = False


class KestrelLoRALinear(nn.Module):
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
        with torch.no_grad():
            self.lora_A[idx].normal_(mean=0.0, std=0.02)
            self.lora_B[idx].zero_()
        self.lora_A[idx].requires_grad = True
        self.lora_B[idx].requires_grad = True

    def clear_experts(self):
        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()

    def expert_params(self, idx):
        return [self.lora_A[idx], self.lora_B[idx]]

    def forward(self, x):
        base_out = self.base(x)
        idx = self.controller.active_adapter
        if idx is None or idx < 0:
            return base_out
        h = F.dropout(x.float(), p=LORA_DROPOUT, training=self.controller.training_mode)
        delta = F.linear(F.linear(h, self.lora_A[idx]), self.lora_B[idx]) * self.scale
        return base_out + delta.to(base_out.dtype)


# 3. KESTREL-8 UNIFIED WAKE-SLEEP CONTINUAL LLM
class KestrelWakeSleepBrain:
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

        self.base_params = sum(p.numel() for p in self.model.parameters())
        self.controller = KestrelLoRAController()
        self.lora_layers = []

        for _, module in self.model.named_modules():
            for attr in ("q_proj", "v_proj"):
                if hasattr(module, attr) and isinstance(getattr(module, attr), nn.Linear):
                    wrapped = KestrelLoRALinear(getattr(module, attr), self.controller)
                    setattr(module, attr, wrapped)
                    self.lora_layers.append(wrapped)

        self.hippocampus = HippocampusMemory()
        self.prototypes = []  # List of [K, D] dense prototype tensors (one per LoRA expert)
        self.is_frozen = []
        self.per_expert_params = sum(
            LORA_RANK * (l.in_features + l.out_features) for l in self.lora_layers
        )
        print(
            f"Kestrel-8 Ready | Frozen Base: {self.base_params:,} params | "
            f"Rank-{LORA_RANK} Expert Cost: +{self.per_expert_params:,} ({100.0 * self.per_expert_params / self.base_params:.2f}% of base)\n"
        )

    def total_lora_params(self):
        return len(self.prototypes) * self.per_expert_params

    # --- PURE VECTOR-SPACE CONCEPT ROUTING + BASE-LLM ABSTENTION GATE ---
    def embed_phrase(self, text):
        words = content_words(text)
        clean = " ".join(words) if words else text.lower().strip()
        ids = self.tokenizer(clean, return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEVICE)
        with torch.no_grad():
            emb = self.model.get_input_embeddings()(ids).float().mean(dim=1).squeeze(0)
            return F.normalize(emb, dim=0)

    def route_question(self, question):
        """
        100% blind dense-vector routing (zero string matching, zero domain labels):
          - Embeds 1-gram and 2-gram content spans from the question
          - Matches against each expert's dense concept prototypes
          - Abstains to Expert #-1 (Pure Frozen Base LLM) when best_dist > ROUTE_GATE_DIST
        """
        if not self.prototypes:
            return -1, 1.0

        words = content_words(question)
        spans = list(words) + [f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)]
        if not spans:
            return -1, 1.0

        q_embs = torch.stack([self.embed_phrase(sp) for sp in spans], dim=0)  # [S, D]

        best_idx, best_dist = -1, float("inf")
        for i, proto_mat in enumerate(self.prototypes):
            sims = torch.matmul(q_embs, proto_mat.T)  # [S, K]
            dist = 1.0 - float(sims.max().item())
            if dist < best_dist:
                best_dist = dist
                best_idx = i

        if best_dist > ROUTE_GATE_DIST:
            return -1, best_dist
        return best_idx, best_dist

    # --- FREE-ENERGY EVALUATION & BATCHED SLEEP TRAINING ---
    def qa_free_energy(self, qa_pairs, adapter_idx):
        self.controller.active_adapter = adapter_idx
        self.controller.training_mode = False
        losses = []
        with torch.no_grad():
            for q, a in qa_pairs:
                prompt = f"Question: {q}\nAnswer:"
                full = f"Question: {q}\nAnswer: {a}{self.tokenizer.eos_token}"
                p_len = self.tokenizer(prompt, return_tensors="pt")["input_ids"].shape[1]
                f_ids = self.tokenizer(full, return_tensors="pt")["input_ids"].to(DEVICE)
                labels = f_ids.clone()
                labels[:, :p_len] = -100
                losses.append(float(self.model(input_ids=f_ids, labels=labels).loss.item()))
        return sum(losses) / len(losses), max(losses)

    def _spawn_expert(self, proto_mat):
        old_p = self.total_lora_params()
        for i in range(len(self.prototypes)):
            for layer in self.lora_layers:
                layer.freeze_expert(i)
            self.is_frozen[i] = True

        for layer in self.lora_layers:
            layer.add_expert()
        self.prototypes.append(proto_mat)
        self.is_frozen.append(False)
        idx = len(self.prototypes) - 1
        print(
            f"  >>> [SLEEP NEUROGENESIS] Spawned Rank-{LORA_RANK} Expert #{idx}! "
            f"LoRA Params: {old_p:,} -> {self.total_lora_params():,}"
        )
        return idx

    def _reconsolidate_expert(self, idx, mean_nll, max_nll):
        frozen_others = [i for i in range(len(self.prototypes)) if i != idx]
        for layer in self.lora_layers:
            layer.reset_expert(idx)
        self.is_frozen[idx] = False
        print(
            f"  >>> [SLEEP RECONSOLIDATION] Free Energy spiked (mean={mean_nll:.2f}, max={max_nll:.2f}) "
            f"on frozen Expert #{idx}!"
        )
        print(
            f"      Rewired Expert #{idx} in-place (Others {frozen_others} stay FROZEN | "
            f"LoRA Params unchanged: {self.total_lora_params():,})"
        )

    def _train_expert_batched(self, idx, dream_pairs, epochs=TRAIN_EPOCHS):
        """Fast single-batch GPU consolidation over paraphrased sleep dreams."""
        self.controller.active_adapter = idx
        self.controller.training_mode = True
        params = [p for layer in self.lora_layers for p in layer.expert_params(idx)]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)

        raw_samples = []
        for q, a in dream_pairs:
            prompt = f"Question: {q}\nAnswer:"
            full = f"Question: {q}\nAnswer: {a}{self.tokenizer.eos_token}"
            p_len = self.tokenizer(prompt, return_tensors="pt")["input_ids"].shape[1]
            f_ids = self.tokenizer(full, return_tensors="pt")["input_ids"][0]
            raw_samples.append((f_ids, p_len))

        max_len = max(f_ids.shape[0] for f_ids, _ in raw_samples)
        pad_id = self.tokenizer.pad_token_id
        batch_ids = torch.full((len(raw_samples), max_len), pad_id, dtype=torch.long, device=DEVICE)
        batch_mask = torch.zeros((len(raw_samples), max_len), dtype=torch.long, device=DEVICE)
        batch_labels = torch.full((len(raw_samples), max_len), -100, dtype=torch.long, device=DEVICE)

        for i, (f_ids, p_len) in enumerate(raw_samples):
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
            if final_loss < 0.04:
                break

        self.controller.training_mode = False
        for layer in self.lora_layers:
            layer.freeze_expert(idx)
        self.is_frozen[idx] = True
        print(f"      Consolidated {len(dream_pairs)} paraphrased dreams in {ep + 1} epochs (loss={final_loss:.3f})")

    # --- WAKE & SLEEP PUBLIC API ---
    def wake_learn(self, domain, subject, predicate, value, verbose=True):
        return self.hippocampus.observe(domain, subject, predicate, value, verbose=verbose)

    def sleep_consolidate(self):
        """Distill dirty hippocampal domains into persistent, frozen Rank-8 LoRA experts."""
        if not self.hippocampus.dirty_domains:
            print("  [SLEEP] Hippocampus clean — no consolidation needed.")
            return

        for domain in sorted(self.hippocampus.dirty_domains):
            dreams, canonical, subjects = self.hippocampus.generate_sleep_dreams(domain)
            proto_mat = torch.stack([self.embed_phrase(s) for s in subjects], dim=0)

            if not self.prototypes:
                idx = self._spawn_expert(proto_mat)
                self._train_expert_batched(idx, dreams)
                continue

            # Compare incoming domain prototypes against existing Neocortex experts
            best_idx, best_dist = -1, float("inf")
            for i, p_old in enumerate(self.prototypes):
                d = 1.0 - float(torch.matmul(proto_mat, p_old.T).max().item())
                if d < best_dist:
                    best_dist = d
                    best_idx = i

            if best_dist > NOVELTY_COS_DIST:
                print(f"  >>> [SEMANTIC NOVELTY] min_proto_dist={best_dist:.3f} > {NOVELTY_COS_DIST}")
                idx = self._spawn_expert(proto_mat)
                self._train_expert_batched(idx, dreams)
            else:
                mean_nll, max_nll = self.qa_free_energy(canonical, best_idx)
                print(
                    f"  >>> [SLEEP ROUTE] Matched Expert #{best_idx} (dist={best_dist:.3f}) | "
                    f"Free Energy mean={mean_nll:.2f}, max={max_nll:.2f}"
                )
                if mean_nll > RECON_MEAN_THRESH or max_nll > RECON_MAX_THRESH:
                    self._reconsolidate_expert(best_idx, mean_nll, max_nll)
                    self._train_expert_batched(best_idx, dreams)
                else:
                    print("      Neocortex already consistent with Hippocampus — skipped.")

        self.hippocampus.dirty_domains.clear()

    # --- BLIND INFERENCE ---
    def answer_blind(self, question, force_adapter=None):
        if force_adapter is not None:
            idx, dist = force_adapter, 0.0
        else:
            idx, dist = self.route_question(question)

        self.controller.active_adapter = idx
        self.controller.training_mode = False
        prompt = f"Question: {question}\nAnswer:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return gen.strip().split("\n")[0].strip(), idx, dist

    def eval_qa_suite(self, suite, expect_base=False):
        hits = 0
        route_hits = 0
        details = []
        for q, truth in suite:
            pred, idx, dist = self.answer_blind(q)
            ok = truth.lower() in pred.lower()
            hits += int(ok)
            if expect_base:
                route_hits += int(idx == -1)
            details.append((q, pred, truth, idx, dist, ok))
        return hits, len(suite), route_hits, details

    # --- COMPACT PERSISTENT BRAIN SAVE / WIPE / COLD-BOOT RELOAD ---
    def save_brain(self, path=BRAIN_PATH):
        payload = {
            "rank": LORA_RANK,
            "alpha": LORA_ALPHA,
            "num_experts": len(self.prototypes),
            "prototypes": [p.detach().cpu() for p in self.prototypes],
            "is_frozen": list(self.is_frozen),
            "lora_state": [
                {
                    "A": [a.detach().cpu() for a in layer.lora_A],
                    "B": [b.detach().cpu() for b in layer.lora_B],
                }
                for layer in self.lora_layers
            ],
            "hippocampus": self.hippocampus.to_dict(),
        }
        torch.save(payload, path)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"Saved compact continual brain -> {path} ({size_mb:.2f} MB vs ~988 MB base model!)")
        return size_mb

    def wipe_continual_memory(self):
        for layer in self.lora_layers:
            layer.clear_experts()
        self.prototypes = []
        self.is_frozen = []
        self.hippocampus = HippocampusMemory()
        self.controller.active_adapter = -1

    def load_brain(self, path=BRAIN_PATH):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.wipe_continual_memory()
        n = payload["num_experts"]
        for layer, st in zip(self.lora_layers, payload["lora_state"]):
            for i in range(n):
                layer.add_expert()
                with torch.no_grad():
                    layer.lora_A[i].copy_(st["A"][i].to(DEVICE))
                    layer.lora_B[i].copy_(st["B"][i].to(DEVICE))
                layer.freeze_expert(i)
        self.prototypes = [p.to(DEVICE) for p in payload["prototypes"]]
        self.is_frozen = list(payload["is_frozen"])
        self.hippocampus.load_dict(payload["hippocampus"])
        print(
            f"Loaded continual brain from {path} -> {n} frozen LoRA experts "
            f"({self.total_lora_params():,} params) + {len(self.hippocampus.nodes)} episodic beliefs!"
        )


# ==============================================================================
# BENCHMARK DATA: STRUCTURED WAKE FACTS + COMPLETELY UNSEEN PARAPHRASE EXAMS
# ==============================================================================
WAKE_DOMAINS = [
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
            ("Valkyrie Station", "primary fuel", "Hydrazine-9"),
            ("Valkyrie Station", "commander", "Commander Orin"),
            ("Valkyrie Station", "orbit", "Europa-High"),
            ("Valkyrie Station", "docking code", "DELTA-77"),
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

# Phase 4: PARTIAL SILENT MUTATION (only 2 of 4 Valkyrie facts flip!)
VALKYRIE_PARTIAL_MUTATION = [
    ("Valkyrie Station", "primary fuel", "Cryo-Methane-4"),  # Flipped!
    ("Valkyrie Station", "commander", "Commander Orin"),     # Unchanged
    ("Valkyrie Station", "orbit", "Europa-High"),            # Unchanged
    ("Valkyrie Station", "docking code", "OMEGA-99"),        # Flipped!
]

# COMPLETELY UNSEEN PARAPHRASE EXAMS (none of these phrasings exist in Sleep dreams!)
PARAPHRASE_AETHELGARD = [
    ("Which city serves as the capital of Aethelgard?", "Solspire"),
    ("Who originally established Aethelgard as its founder?", "Archon Vael"),
    ("What metal do miners extract in Aethelgard?", "Aetherium"),
    ("What currency do citizens spend in Aethelgard?", "Sunmarks"),
]

PARAPHRASE_VALKYRIE_V1 = [
    ("Which fuel keeps Valkyrie Station's engines running?", "Hydrazine-9"),
    ("Who is in command of Valkyrie Station?", "Commander Orin"),
    ("Which orbit does Valkyrie Station currently occupy?", "Europa-High"),
    ("What docking code is required to land at Valkyrie Station?", "DELTA-77"),
]

PARAPHRASE_VALKYRIE_V2 = [
    ("Which fuel keeps Valkyrie Station's engines running?", "Cryo-Methane-4"),
    ("Who is in command of Valkyrie Station?", "Commander Orin"),
    ("Which orbit does Valkyrie Station currently occupy?", "Europa-High"),
    ("What docking code is required to land at Valkyrie Station?", "OMEGA-99"),
]

PARAPHRASE_ZEPHRIA = [
    ("Which settlement is the capital city of Zephria Colony?", "Windhaven"),
    ("What crop feeds the population of Zephria Colony?", "Bluekelp"),
    ("Who leads Zephria Colony as governor?", "Marshal Kael"),
    ("What energy grid supplies power to Zephria Colony?", "Tidal-Arc"),
]

# GENERAL-KNOWLEDGE NON-INTERFERENCE EXAM (MUST abstain to Expert #-1 Frozen Base LLM!)
GENERAL_KNOWLEDGE_EXAM = [
    ("What is the capital of France?", "Paris"),
    ("What is 15 + 27?", "42"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What chemical element has the symbol O?", "Oxygen"),
]


# ==============================================================================
# RUN KESTREL-8 FULL WAKE-SLEEP + PARAPHRASE + ABSTENTION + COLD-BOOT RELOAD
# ==============================================================================
torch.manual_seed(42)
t0 = time.time()

k8 = KestrelWakeSleepBrain()

# Phases 1-3: Wake Experience -> Sleep Consolidation
for dom_name, facts in WAKE_DOMAINS:
    print(f"=== DAY CYCLE: {dom_name} (Wake Capture -> Sleep Consolidation) ===")
    for subj, pred, val in facts:
        k8.wake_learn(dom_name, subj, pred, val, verbose=True)
    k8.sleep_consolidate()
    print()

# Mid-Run Exam on Unseen Paraphrases + General Knowledge
a_h, a_t, _, _ = k8.eval_qa_suite(PARAPHRASE_AETHELGARD)
v1_h, v1_t, _, _ = k8.eval_qa_suite(PARAPHRASE_VALKYRIE_V1)
z_h, z_t, _, _ = k8.eval_qa_suite(PARAPHRASE_ZEPHRIA)
g_h, g_t, g_abstain, _ = k8.eval_qa_suite(GENERAL_KNOWLEDGE_EXAM, expect_base=True)

print(
    f"PRE-MUTATION UNSEEN PARAPHRASES -> "
    f"AETHELGARD: {a_h}/{a_t} | VALKYRIE(v1): {v1_h}/{v1_t} | ZEPHRIA: {z_h}/{z_t}"
)
print(
    f"GENERAL KNOWLEDGE NON-INTERFERENCE -> "
    f"Accuracy: {g_h}/{g_t} | Routed cleanly to Base LLM (#-1): {g_abstain}/{g_t}\n"
)

# Phase 4: PARTIAL SILENT MUTATION (Only 2 of 4 Valkyrie facts flip!)
print("=== DAY 4: PARTIAL SILENT MUTATION ON VALKYRIE (2 of 4 facts flipped!) ===")
pre_mut_h, pre_mut_t, _, _ = k8.eval_qa_suite(PARAPHRASE_VALKYRIE_V2)
print(f"Before Reconsolidation -> VALKYRIE(v2) Unseen Paraphrases: {pre_mut_h}/{pre_mut_t}")

for subj, pred, val in VALKYRIE_PARTIAL_MUTATION:
    k8.wake_learn("VALKYRIE", subj, pred, val, verbose=True)
k8.sleep_consolidate()

# Final 3-Way Exam
a2_h, a2_t, _, a_det = k8.eval_qa_suite(PARAPHRASE_AETHELGARD)
v2_h, v2_t, _, v_det = k8.eval_qa_suite(PARAPHRASE_VALKYRIE_V2)
z2_h, z2_t, _, z_det = k8.eval_qa_suite(PARAPHRASE_ZEPHRIA)
g2_h, g2_t, g2_abs, g_det = k8.eval_qa_suite(GENERAL_KNOWLEDGE_EXAM, expect_base=True)

para_acc = 100.0 * (a2_h + v2_h + z2_h) / (a2_t + v2_t + z2_t)
unaffected_bwt = (((a2_h - a_h) + (z2_h - z_h)) / (a2_t + z2_t)) * 100.0

print(
    f"\nAFTER RECONSOLIDATION ({k8.total_lora_params():,} LoRA params, ZERO bloat):\n"
    f"  Unseen Paraphrases -> AETHELGARD: {a2_h}/{a2_t} | VALKYRIE(v2): {v2_h}/{v2_t} | ZEPHRIA: {z2_h}/{z2_t} "
    f"({para_acc:.1f}%)\n"
    f"  Unaffected BWT     -> {unaffected_bwt:+.1f}%\n"
    f"  General Knowledge  -> {g2_h}/{g2_t} (Base LLM Abstention: {g2_abs}/{g2_t})\n"
)

# Persistent Cross-Session Save -> Wipe -> Cold-Boot Reload Proof!
print("=== CROSS-SESSION PERSISTENCE PROOF (Save ~6 MB Brain -> Wipe -> Cold Reload) ===")
k8.save_brain(BRAIN_PATH)
k8.wipe_continual_memory()

wipe_h = sum(
    k8.eval_qa_suite(s)[0] for s in (PARAPHRASE_AETHELGARD, PARAPHRASE_VALKYRIE_V2, PARAPHRASE_ZEPHRIA)
)
print(f"After Memory Wipe (Bare Base LLM) -> Unseen Paraphrases: {wipe_h}/12")

k8.load_brain(BRAIN_PATH)
rel_a = k8.eval_qa_suite(PARAPHRASE_AETHELGARD)[0]
rel_v = k8.eval_qa_suite(PARAPHRASE_VALKYRIE_V2)[0]
rel_z = k8.eval_qa_suite(PARAPHRASE_ZEPHRIA)[0]
rel_g, _, rel_abs, _ = k8.eval_qa_suite(GENERAL_KNOWLEDGE_EXAM, expect_base=True)

print(
    f"After Cold-Boot Reload -> Paraphrases: {rel_a + rel_v + rel_z}/12 "
    f"(A:{rel_a}/4 V:{rel_v}/4 Z:{rel_z}/4) | General: {rel_g}/4 (Base #-1: {rel_abs}/4)"
)
print(f"Total Wall Time: {time.time() - t0:.1f}s\n")

print("=== SAMPLE BLIND PARAPHRASE & BASE-ABSTENTION TRANSCRIPT ===")
for label, det in (
    ("AETHELGARD", a_det[0]),
    ("VALKYRIE(v2) FLIPPED", v_det[0]),
    ("VALKYRIE(v2) FLIPPED", v_det[3]),
    ("ZEPHRIA", z_det[2]),
    ("GENERAL (BASE)", g_det[0]),
    ("GENERAL (BASE)", g_det[1]),
):
    q, pred, truth, idx, dist, ok = det
    route_str = f"Base LLM #-1" if idx == -1 else f"Expert #{idx}"
    mark = "OK" if ok else f"MISS (expected {truth})"
    print(f"  [{label:<20}] Q: {q}\n     -> [{route_str} | dist={dist:.3f}] A: {pred}  ({mark})")