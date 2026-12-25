from collections import Counter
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
BRAIN_PATH = "kestrel_v10a_unified.pt"

LORA_RANK = 8
LORA_ALPHA = 16.0
LORA_DROPOUT = 0.05
NOVELTY_COS_DIST = 0.42
ROUTE_GATE_DIST = 0.25
RECON_MEAN_THRESH = 1.25
RECON_PEAK_TOK_THRESH = 2.50  # Catches single-token fact flips inside boilerplate sentences!
TRAIN_EPOCHS = 55
LR = 1.4e-3

STOPWORDS = {
    "what", "who", "where", "which", "when", "why", "how", "is", "are", "was", "were",
    "the", "a", "an", "of", "in", "on", "to", "for", "at", "by", "from", "with", "do",
    "does", "fetch", "state", "both", "name", "identify", "tell", "me", "and", "or",
    "then", "them", "run", "apply", "applying", "execute", "compute", "core", "temp",
    "shield", "draw", "commander", "docking", "code", "values", "value", "output",
    "question", "answer", "alpha", "beta", "node", "unit", "sector", "relay",
}


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def norm_key(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\-_]", "", text.lower())).strip()


def content_words(text):
    cleaned = re.sub(r"'s\b", "", text.lower())
    words = re.findall(r"[a-zA-Z]+", cleaned)
    filtered = [w for w in words if len(w) > 1 and w not in STOPWORDS]
    return filtered if filtered else words


# 1. UNIFIED WAKE HIPPOCAMPUS
class UnifiedHippocampus:
    def __init__(self):
        self.facts = {}
        self.dirty_worlds = set()

    def observe_fact(self, world, subject, predicate, value, verbose=True):
        key = f"{norm_key(world)}::{norm_key(subject)}::{norm_key(predicate)}"
        val = str(value).strip()
        ts = utc_now()
        if key not in self.facts:
            self.facts[key] = {
                "world": world.strip().upper(),
                "subject": subject.strip(),
                "predicate": predicate.strip(),
                "value": val,
                "version": 1,
                "updated_at": ts,
            }
            self.dirty_worlds.add(world.strip().upper())
            if verbose:
                print(f"  [WAKE FACT]  ({world}) {subject} | {predicate} = {val}")
            return "NEUROGENESIS"

        node = self.facts[key]
        if norm_key(node["value"]) == norm_key(val):
            return "CONFIRMED"

        old = node["value"]
        node["value"] = val
        node["version"] += 1
        node["updated_at"] = ts
        self.dirty_worlds.add(node["world"])
        if verbose:
            print(f"  [WAKE RECON] ({node['world']}) {node['subject']} | {node['predicate']}: '{old}' -> '{val}' (v{node['version']})")
        return "RECONSOLIDATE"

    def world_nodes(self, world):
        w = world.strip().upper()
        return [n for n in self.facts.values() if n["world"] == w]

    def build_world_dreams(self, world):
        """Factual QA + generic-op extraction dreams (ZERO mention of ZORV/KRYN!)."""
        nodes = self.world_nodes(world)
        dreams = []
        canonical = []
        subjects = sorted({n["subject"] for n in nodes})
        by_pred = {n["predicate"].lower(): n for n in nodes}

        for n in nodes:
            s, p, v = n["subject"], n["predicate"], n["value"]
            canonical.append((f"What is the {p} of {s}?", f"The {p} of {s} is {v}."))
            dreams.append((f"What is the {p} of {s}?", f"The {p} of {s} is {v}."))
            dreams.append((f"Identify the {p} for {s}.", f"The {p} of {s} is {v}."))

        if "core temp" in by_pred and "shield draw" in by_pred:
            s = by_pred["core temp"]["subject"]
            a = int(by_pred["core temp"]["value"])
            b = int(by_pred["shield draw"]["value"])
            generic_ops = [
                ("SUM", f"{a} + {b} = {a + b} | ANS: {a + b}"),
                ("DIFF", f"{a} - {b} = {a - b} | ANS: {a - b}"),
                ("PROD", f"{a} * {b} = {a * b} | ANS: {a * b}"),
                ("MAX", f"max({a}, {b}) = {max(a, b)} | ANS: {max(a, b)}"),
                ("MIN", f"min({a}, {b}) = {min(a, b)} | ANS: {min(a, b)}"),
            ]
            for op, tail in generic_ops:
                q = f"Fetch the core temp and shield draw of {s}, then apply {op}."
                ans = f"For {s}, core temp is {a} and shield draw is {b}. Applying {op} on ({a}, {b}): {tail}"
                dreams.append((q, ans))
                if op == "SUM":
                    canonical.append((q, ans))

        return dreams, canonical, subjects

    def to_dict(self):
        return {"facts": self.facts, "dirty_worlds": sorted(self.dirty_worlds)}

    def load_dict(self, data):
        self.facts = data.get("facts", {})
        self.dirty_worlds = set(data.get("dirty_worlds", []))


# 2. PURE-PYTORCH UNIFIED LoRA BANK
class UnifiedLoRAController:
    def __init__(self):
        self.active_adapter = -1
        self.training_mode = False


class UnifiedLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, controller: UnifiedLoRAController, rank=LORA_RANK, alpha=LORA_ALPHA):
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
        self.lora_A.append(nn.Parameter(torch.randn(self.rank, self.in_features, device=dev, dtype=torch.float32) * 0.02))
        self.lora_B.append(nn.Parameter(torch.zeros(self.out_features, self.rank, device=dev, dtype=torch.float32)))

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


# 3. KESTREL-10A UNIFIED CONTINUAL MIND
class KestrelUnifiedBrain:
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

        self.controller = UnifiedLoRAController()
        self.lora_layers = []
        for _, module in self.model.named_modules():
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(module, attr) and isinstance(getattr(module, attr), nn.Linear):
                    wrapped = UnifiedLoRALinear(getattr(module, attr), self.controller)
                    setattr(module, attr, wrapped)
                    self.lora_layers.append(wrapped)

        self.hippocampus = UnifiedHippocampus()
        self.prototypes = []
        self.expert_kinds = []
        self.expert_names = []
        self.per_expert_params = sum(LORA_RANK * (l.in_features + l.out_features) for l in self.lora_layers)
        print(f"Kestrel-10A Unified Brain Ready | Rank-{LORA_RANK} Expert Cost: +{self.per_expert_params:,} params\n")

    def total_lora_params(self):
        return len(self.prototypes) * self.per_expert_params

    def embed_span(self, text):
        ids = self.tokenizer(text.lower().strip(), return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEVICE)
        with torch.no_grad():
            e = self.model.get_input_embeddings()(ids).float().squeeze(0) - self.emb_mean
            sig = torch.cat([e[0], e[-1], e.mean(dim=0)], dim=0)
            return F.normalize(sig, dim=0)

    def route_ordered(self, text):
        if not self.prototypes:
            return []
        words = content_words(text)
        if not words:
            return []

        spans = [(i, words[i]) for i in range(len(words))]
        spans += [(i, f"{words[i]} {words[i + 1]}") for i in range(len(words) - 1)]
        span_embs = torch.stack([self.embed_span(sp) for _, sp in spans], dim=0)

        first_pos = {}
        for idx, proto in enumerate(self.prototypes):
            sims = torch.matmul(span_embs, proto.T).max(dim=1).values
            for s_i, sim in enumerate(sims.tolist()):
                if (1.0 - sim) <= ROUTE_GATE_DIST:
                    pos = spans[s_i][0]
                    if idx not in first_pos or pos < first_pos[idx]:
                        first_pos[idx] = pos
        return [idx for idx, _ in sorted(first_pos.items(), key=lambda x: x[1])]

    def _batch_train(self, idx, prefix_target_pairs, epochs=TRAIN_EPOCHS):
        self.controller.active_adapter = idx
        self.controller.training_mode = True
        params = [p for layer in self.lora_layers for p in layer.expert_params(idx)]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)

        raw = []
        for pref, tgt in prefix_target_pairs:
            full = f"{pref} {tgt}{self.tokenizer.eos_token}"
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
            opt.zero_grad()
            loss = self.model(input_ids=batch_ids, attention_mask=batch_mask, labels=batch_labels).loss
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            final_loss = float(loss.item())
            if final_loss < 0.020:
                break

        self.controller.training_mode = False
        for layer in self.lora_layers:
            layer.freeze_expert(idx)
        print(f"      Consolidated {len(prefix_target_pairs)} samples in {ep + 1} epochs (loss={final_loss:.3f})")

    def _free_energy(self, prefix_target_pairs, idx):
        """Returns (mean_seq_nll, peak_token_nll) so 1-digit fact mutations cannot hide behind boilerplate."""
        self.controller.active_adapter = idx
        self.controller.training_mode = False
        seq_losses, peak_losses = [], []
        with torch.no_grad():
            for pref, tgt in prefix_target_pairs:
                full = f"{pref} {tgt}{self.tokenizer.eos_token}"
                p_len = self.tokenizer(pref, return_tensors="pt")["input_ids"].shape[1]
                f_ids = self.tokenizer(full, return_tensors="pt")["input_ids"].to(DEVICE)
                labels = f_ids.clone()
                labels[:, :p_len] = -100
                logits = self.model(input_ids=f_ids).logits[:, :-1, :].float()
                shift_labels = labels[:, 1:]
                tok_nll = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    shift_labels.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                )
                valid = tok_nll[shift_labels.reshape(-1) != -100]
                seq_losses.append(float(valid.mean().item()))
                peak_losses.append(float(valid.max().item()))
        return sum(seq_losses) / len(seq_losses), max(peak_losses)

    def _spawn_or_recon(self, name, kind, proto, train_pairs, check_pairs):
        if not self.prototypes:
            for layer in self.lora_layers:
                layer.add_expert()
            self.prototypes.append(proto)
            self.expert_kinds.append(kind)
            self.expert_names.append(name)
            print(f"  >>> [{kind} NEUROGENESIS] Spawned Expert #0 ({name}) | LoRA Params: {self.total_lora_params():,}")
            self._batch_train(0, train_pairs)
            return 0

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
            self.expert_kinds.append(kind)
            self.expert_names.append(name)
            idx = len(self.prototypes) - 1
            print(
                f"  >>> [{kind} NEUROGENESIS] Novel signature (dist={dist:.3f} > {NOVELTY_COS_DIST}) -> "
                f"Spawned Expert #{idx} ({name}) | Params: {old_p:,} -> {self.total_lora_params():,}"
            )
            self._batch_train(idx, train_pairs)
            return idx

        mean_nll, peak_tok = self._free_energy(check_pairs, routed)
        print(
            f"  >>> [SLEEP ROUTE] Matched {self.expert_kinds[routed]} Expert #{routed} (dist={dist:.3f}) | "
            f"Free Energy mean={mean_nll:.2f}, peak_tok={peak_tok:.2f}"
        )
        if mean_nll > RECON_MEAN_THRESH or peak_tok > RECON_PEAK_TOK_THRESH:
            others = [i for i in range(len(self.prototypes)) if i != routed]
            for layer in self.lora_layers:
                layer.reset_expert(routed)
            print(
                f"  >>> [{kind} RECONSOLIDATION] Peak-token surprise ({peak_tok:.2f} > {RECON_PEAK_TOK_THRESH}) on frozen Expert #{routed}! "
                f"Rewired in-place (Others {others} stay FROZEN | Params unchanged: {self.total_lora_params():,})"
            )
            self._batch_train(routed, train_pairs)
        return routed

    def wake_fact(self, world, subject, predicate, value):
        return self.hippocampus.observe_fact(world, subject, predicate, value)

    def sleep_consolidate_worlds(self):
        for world in sorted(self.hippocampus.dirty_worlds):
            dreams, canonical, subjects = self.hippocampus.build_world_dreams(world)
            proto_texts = []
            for s in subjects:
                proto_texts.append(s)
                cw = content_words(s)
                if cw:
                    proto_texts.append(cw[0])
            proto = torch.stack([self.embed_span(t) for t in sorted(set(proto_texts))], dim=0)
            train_pt = [(f"Question: {q}\nAnswer:", a) for q, a in dreams]
            check_pt = [(f"Question: {q}\nAnswer:", a) for q, a in canonical]
            self._spawn_or_recon(world, "FACT", proto, train_pt, check_pt)
        self.hippocampus.dirty_worlds.clear()

    def learn_skill(self, skill_name, prefix_target_pairs):
        counts = Counter()
        for pref, _ in prefix_target_pairs:
            q_part = pref.split("\nAnswer:")[0]
            for w in set(content_words(q_part)):
                counts[w] += 1
        trigger = counts.most_common(1)[0][0]
        proto = self.embed_span(trigger).unsqueeze(0)
        self._spawn_or_recon(skill_name, "SKILL", proto, prefix_target_pairs, prefix_target_pairs[:6])

    def ask(self, question, mode="unified", max_new_tokens=65):
        ordered = [] if mode == "base" else self.route_ordered(question)
        prompt = f"Question: {question}\nAnswer:"
        input_ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"].to(DEVICE)
        self.controller.training_mode = False

        if mode in ("base", "static") or len(ordered) <= 1:
            active = ordered[:1] if ordered else []
            self.controller.active_adapter = active[0] if active else -1
            with torch.no_grad():
                out_ids = self.model.generate(
                    input_ids=input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            gen = self.tokenizer.decode(out_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
            return gen.strip().split("\n")[0].strip(), active

        # KESTREL-10A: DYNAMIC CROSS-MODAL MID-SENTENCE SWITCHING (FACT -> SKILL)
        fact_idxs = [i for i in ordered if self.expert_kinds[i] == "FACT"]
        skill_idxs = [i for i in ordered if self.expert_kinds[i] == "SKILL"]
        cur = fact_idxs[0] if fact_idxs else ordered[0]
        trace = [cur]
        gen_ids = []
        eos_id = self.tokenizer.eos_token_id
        switched_to_skill = False

        with torch.no_grad():
            for _ in range(max_new_tokens):
                self.controller.active_adapter = cur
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

                if not switched_to_skill and skill_idxs and re.search(r"\)\s*:\s*$", gen_text):
                    cur = skill_idxs[0]
                    trace.append(cur)
                    switched_to_skill = True

        gen = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip().split("\n")[0].strip()
        return gen, trace

    def save_brain(self, path=BRAIN_PATH):
        payload = {
            "num_experts": len(self.prototypes),
            "prototypes": [p.detach().cpu() for p in self.prototypes],
            "expert_kinds": list(self.expert_kinds),
            "expert_names": list(self.expert_names),
            "lora_state": [
                {"A": [a.detach().cpu() for a in l.lora_A], "B": [b.detach().cpu() for b in l.lora_B]}
                for l in self.lora_layers
            ],
            "hippocampus": self.hippocampus.to_dict(),
        }
        torch.save(payload, path)
        mb = os.path.getsize(path) / (1024 * 1024)
        print(f"Saved unified brain -> {path} ({mb:.2f} MB | {len(self.prototypes)} experts: {self.expert_names})")
        return mb

    def wipe_memory(self):
        for l in self.lora_layers:
            l.clear_experts()
        self.prototypes, self.expert_kinds, self.expert_names = [], [], []
        self.hippocampus = UnifiedHippocampus()
        self.controller.active_adapter = -1

    def load_brain(self, path=BRAIN_PATH):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.wipe_memory()
        n = payload["num_experts"]
        for l, st in zip(self.lora_layers, payload["lora_state"]):
            for i in range(n):
                l.add_expert()
                with torch.no_grad():
                    l.lora_A[i].copy_(st["A"][i].to(DEVICE))
                    l.lora_B[i].copy_(st["B"][i].to(DEVICE))
                l.freeze_expert(i)
        self.prototypes = [p.to(DEVICE) for p in payload["prototypes"]]
        self.expert_kinds = list(payload["expert_kinds"])
        self.expert_names = list(payload["expert_names"])
        self.hippocampus.load_dict(payload["hippocampus"])
        print(f"Cold-loaded unified brain from {path} -> {n} frozen experts {self.expert_names}!")


# ==============================================================================
# SKILL DATA BUILDERS (HELD-OUT FROM TRAINING: (7,4), (6,9), (4,9)!)
# ==============================================================================
DUMMY_ENTITIES = ["Node-A", "Unit-B", "Sector-C", "Relay-D"]


def build_zorv_skill_data():
    pairs = [
        (2, 3), (2, 7), (3, 1), (3, 5), (4, 2), (4, 6), (5, 1), (5, 8),
        (6, 2), (6, 5), (7, 1), (7, 6), (8, 3), (8, 5), (9, 2), (9, 4),
    ]
    data = []
    for idx, (a, b) in enumerate(pairs):
        ent = DUMMY_ENTITIES[idx % len(DUMMY_ENTITIES)]
        ans = f"2*{a} = {2*a}, {2*a} + {b} = {2*a + b} | ANS: {2*a + b}"
        data.append((f"Question: Run ZORV on ({a}, {b}).\nAnswer:", ans))
        data.append((
            f"Question: Fetch the alpha and beta of {ent}, then apply ZORV.\n"
            f"Answer: For {ent}, alpha is {a} and beta is {b}. Applying ZORV on ({a}, {b}):",
            ans,
        ))
    return data


def build_kryn_skill_data():
    pairs = [
        (8, 2), (9, 3), (6, 1), (7, 2), (5, 3), (9, 5), (8, 4), (7, 5),
        (2, 6), (3, 8), (1, 5), (2, 7), (3, 5), (5, 9), (4, 8), (5, 7),
    ]
    data = []
    for idx, (a, b) in enumerate(pairs):
        ent = DUMMY_ENTITIES[idx % len(DUMMY_ENTITIES)]
        if a > b:
            d = a - b
            ans = f"{a} > {b}, {a} - {b} = {d} | STATUS: VENT | DELTA: {d}"
        else:
            d = b - a
            ans = f"{a} <= {b}, {b} - {a} = {d} | STATUS: SEAL | DELTA: {d}"
        data.append((f"Question: Run KRYN on ({a}, {b}).\nAnswer:", ans))
        data.append((
            f"Question: Fetch the alpha and beta of {ent}, then apply KRYN.\n"
            f"Answer: For {ent}, alpha is {a} and beta is {b}. Applying KRYN on ({a}, {b}):",
            ans,
        ))
    return data


# ==============================================================================
# RUN KESTREL-10A
# ==============================================================================
torch.manual_seed(42)
t0 = time.time()

k10a = KestrelUnifiedBrain()

print("=== PHASE 1: WAKE-SLEEP WORLD ACQUISITION (FACTS ONLY) ===")
for w, s, p, v in (
    ("VALKYRIE", "Valkyrie Station", "core temp", "7"),
    ("VALKYRIE", "Valkyrie Station", "shield draw", "4"),
    ("VALKYRIE", "Valkyrie Station", "docking code", "OMEGA-99"),
    ("HYPERION", "Hyperion Base", "core temp", "6"),
    ("HYPERION", "Hyperion Base", "shield draw", "9"),
    ("HYPERION", "Hyperion Base", "commander", "Dr. Nira"),
):
    k10a.wake_fact(w, s, p, v)
k10a.sleep_consolidate_worlds()

print("\n=== PHASE 2: PROCEDURAL SKILL ACQUISITION (SKILLS ONLY) ===")
k10a.learn_skill("ZORV", build_zorv_skill_data())
k10a.learn_skill("KRYN", build_kryn_skill_data())

COMPOSITION_EXAM_V1 = [
    ("Fetch the core temp and shield draw of Valkyrie Station, then apply ZORV.", "ANS: 18"),
    ("Fetch the core temp and shield draw of Valkyrie Station, then apply KRYN.", "STATUS: VENT | DELTA: 3"),
    ("Fetch the core temp and shield draw of Hyperion Base, then apply ZORV.", "ANS: 21"),
    ("Fetch the core temp and shield draw of Hyperion Base, then apply KRYN.", "STATUS: SEAL | DELTA: 3"),
]

print("\n=== PHASE 3: CROSS-MODAL FACT -> SKILL COMPOSITION ABLATION (0 cross-modal training!) ===")
for label, mode_key in (
    ("Base LLM (0 experts)", "base"),
    ("Kestrel-8 (Static Top-1 Fact Only)", "static"),
    ("Kestrel-10A (Dynamic Fact -> Skill Switch)", "unified"),
):
    hits = 0
    for q, exp in COMPOSITION_EXAM_V1:
        ans, trace = k10a.ask(q, mode=mode_key)
        ok = exp in ans
        hits += int(ok)
        if mode_key == "unified":
            route = " -> ".join(f"#{i}({k10a.expert_names[i]})" for i in trace)
            print(f"  [Switch {route}] Q: {q}\n     -> {ans}  ({'PASS' if ok else 'MISS: ' + exp})")
    print(f"--> {label:<44}: {hits}/{len(COMPOSITION_EXAM_V1)}\n")

print("=== PHASE 4: VALKYRIE STATS MUTATE (7,4 -> 4,9) | SKILLS STAY 100% FROZEN! ===")
k10a.wake_fact("VALKYRIE", "Valkyrie Station", "core temp", "4")
k10a.wake_fact("VALKYRIE", "Valkyrie Station", "shield draw", "9")
k10a.sleep_consolidate_worlds()

COMPOSITION_EXAM_V2 = [
    ("Fetch the core temp and shield draw of Valkyrie Station, then apply ZORV.", "ANS: 17"),
    ("Fetch the core temp and shield draw of Valkyrie Station, then apply KRYN.", "STATUS: SEAL | DELTA: 5"),
    ("Fetch the core temp and shield draw of Hyperion Base, then apply ZORV.", "ANS: 21"),
    ("Fetch the core temp and shield draw of Hyperion Base, then apply KRYN.", "STATUS: SEAL | DELTA: 3"),
]

print("\nPost-Mutation Cross-Modal Composition (ZORV & KRYN untouched!):")
for q, exp in COMPOSITION_EXAM_V2:
    ans, trace = k10a.ask(q, mode="unified")
    ok = exp in ans
    route = " -> ".join(f"#{i}({k10a.expert_names[i]})" for i in trace)
    print(f"  [Switch {route}] Q: {q}\n     -> {ans}  ({'PASS' if ok else 'MISS: ' + exp})")

GEN_EXAM = [
    ("What is the capital of France?", "Paris"),
    ("What is 15 + 27?", "42"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What chemical element has the symbol O?", "Oxygen"),
]
g_hits, g_abs = 0, 0
for q, tr in GEN_EXAM:
    ans, trace = k10a.ask(q, mode="unified", max_new_tokens=25)
    g_hits += int(tr.lower() in ans.lower())
    g_abs += int(len(trace) == 0)

print("\n=== PHASE 5: COLD-BOOT UNIFIED BRAIN RELOAD PROOF ===")
k10a.save_brain(BRAIN_PATH)
k10a.wipe_memory()
wipe_hits = sum(int(exp in k10a.ask(q)[0]) for q, exp in COMPOSITION_EXAM_V2)
print(f"After Wipe (Bare Base LLM) -> Cross-Modal Exam: {wipe_hits}/4")

k10a.load_brain(BRAIN_PATH)
reload_hits = sum(int(exp in k10a.ask(q)[0]) for q, exp in COMPOSITION_EXAM_V2)
print(f"After Cold Reload          -> Cross-Modal Exam: {reload_hits}/4 | General: {g_hits}/4 (Base Abstention: {g_abs}/4)")
print(f"Total LoRA Params: {k10a.total_lora_params():,} | Wall Time: {time.time() - t0:.1f}s")