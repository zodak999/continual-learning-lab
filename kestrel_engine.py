
"""
Kestrel Engine v2 — Unified Continual Intelligence Core (Model-Agnostic Pure PyTorch)
Combines:
  1. Wake Hippocampus + Fast Episodic World Adapters + Peak-Token Free-Energy Reconsolidation
  2. Deep-Sleep Self-Distillation (compresses episodic worlds -> 1 fixed Neocortex, zero raw labels)
  3. Hippocampal Override Patching (updates mutated Neocortex worlds instantly, re-merges on Sleep)
  4. AST-Verified Hierarchical Self-Teaching Python Tools (Wake Self-Play + Sleep Verification Gate)
  5. Cross-Modal Fact -> Tool Execution + Interactive Autonomous Agent Console + .pt Persistence
"""
import ast
from datetime import datetime, timezone
import gc
import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int,
    "len": len, "list": list, "map": map, "max": max, "min": min,
    "range": range, "reversed": reversed, "round": round, "set": set,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
}

STOPWORDS = {
    "what", "who", "where", "which", "when", "why", "how", "is", "are", "was", "were",
    "the", "a", "an", "of", "in", "on", "to", "for", "at", "by", "from", "with", "do",
    "does", "state", "name", "identify", "tell", "me", "question", "answer", "write",
    "implement", "create", "define", "python", "function", "code", "skill", "procedure",
    "named", "called", "provide", "implementation", "give", "task", "kestrel", "run",
    "capital", "city", "primary", "fuel", "commander", "docking", "readings", "lo_bound",
    "hi_bound", "bound", "bounds", "telemetry", "station", "base", "colony", "closest",
    "symbol", "has",
}


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def norm_key(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\-_]", "", text.lower())).strip()


def content_words(text):
    cleaned = re.sub(r"'s\b", "", text.lower())
    words = re.findall(r"[a-zA-Z_]+", cleaned)
    filtered = [w for w in words if len(w) > 1 and w not in STOPWORDS]
    return filtered if filtered else words


def extract_python_func(raw_text, func_name):
    text = raw_text.replace("\r\n", "\n")
    m_fence = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m_fence:
        text = m_fence.group(1)

    m_def = re.search(rf"(def\s+{re.escape(func_name)}\s*\([^\n]*\):.*)", text, flags=re.DOTALL)
    if not m_def:
        return None

    lines = m_def.group(1).split("\n")
    kept = [lines[0]]
    for ln in lines[1:]:
        if not ln.strip():
            kept.append("")
        elif ln.startswith((" ", "\t")):
            kept.append(ln)
        else:
            break
    return "\n".join(kept).rstrip()


def verify_code(code_str, func_name, test_cases, helper_ns=None, required_calls=()):
    if not code_str:
        return 0, len(test_cases), f"No valid `def {func_name}(...):` block found."

    if required_calls:
        try:
            tree = ast.parse(code_str)
        except SyntaxError as exc:
            return 0, len(test_cases), f"SyntaxError: {exc}"

        defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        redefined = [r for r in required_calls if r in defined]
        if redefined:
            return 0, len(test_cases), f"Must NOT redefine helper skill(s) inline: {redefined}"

        called = {
            n.func.id for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        missing = [r for r in required_calls if r not in called]
        if missing:
            return 0, len(test_cases), f"Must call prerequisite skill(s) {missing} directly!"

    ns = {"__builtins__": SAFE_BUILTINS}
    if helper_ns:
        ns.update(helper_ns)

    try:
        exec(compile(code_str, "<kestrel_sandbox>", "exec"), ns, ns)
    except Exception as exc:
        return 0, len(test_cases), f"Compile/Exec error: {type(exc).__name__}: {exc}"

    fn = ns.get(func_name)
    if not callable(fn):
        return 0, len(test_cases), f"Function `{func_name}` not defined."

    passed, first_err = 0, None
    for args, expected in test_cases:
        try:
            got = fn(*args)
            if got == expected:
                passed += 1
            elif first_err is None:
                first_err = f"{func_name}{args} returned {got!r}, expected {expected!r}"
        except Exception as exc:
            if first_err is None:
                first_err = f"{func_name}{args} raised {type(exc).__name__}: {exc}"

    return passed, len(test_cases), first_err


class _UnifiedController:
    def __init__(self):
        self.mode = "base"   # "base" | "neocortex" | "episodic" | "skill"
        self.idx = -1
        self.training_mode = False


class KestrelUnifiedLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, controller: _UnifiedController, rank=8, alpha=16.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.controller = controller
        self.rank = rank
        self.scale = alpha / rank
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features

        self.neo_A, self.neo_B = None, None
        self.ep_A, self.ep_B = nn.ParameterList(), nn.ParameterList()
        self.sk_A, self.sk_B = nn.ParameterList(), nn.ParameterList()

    def _new_pair(self):
        dev = self.base.weight.device
        return (
            nn.Parameter(torch.randn(self.rank, self.in_features, device=dev, dtype=torch.float32) * 0.02),
            nn.Parameter(torch.zeros(self.out_features, self.rank, device=dev, dtype=torch.float32)),
        )

    def init_or_reset_neocortex(self):
        if self.neo_A is None:
            self.neo_A, self.neo_B = self._new_pair()
        else:
            with torch.no_grad():
                self.neo_A.normal_(0.0, 0.02)
                self.neo_B.zero_()
            self.neo_A.requires_grad = True
            self.neo_B.requires_grad = True

    def freeze_neocortex(self):
        if self.neo_A is not None:
            self.neo_A.requires_grad = False
            self.neo_B.requires_grad = False

    def add_episodic(self):
        a, b = self._new_pair()
        self.ep_A.append(a)
        self.ep_B.append(b)

    def reset_episodic(self, idx):
        with torch.no_grad():
            self.ep_A[idx].normal_(0.0, 0.02)
            self.ep_B[idx].zero_()
        self.ep_A[idx].requires_grad = True
        self.ep_B[idx].requires_grad = True

    def freeze_episodic(self, idx):
        self.ep_A[idx].requires_grad = False
        self.ep_B[idx].requires_grad = False

    def prune_episodic(self):
        self.ep_A, self.ep_B = nn.ParameterList(), nn.ParameterList()

    def add_skill(self):
        a, b = self._new_pair()
        self.sk_A.append(a)
        self.sk_B.append(b)

    def reset_skill(self, idx):
        with torch.no_grad():
            self.sk_A[idx].normal_(0.0, 0.02)
            self.sk_B[idx].zero_()
        self.sk_A[idx].requires_grad = True
        self.sk_B[idx].requires_grad = True

    def freeze_skill(self, idx):
        self.sk_A[idx].requires_grad = False
        self.sk_B[idx].requires_grad = False

    def clear_all(self):
        self.neo_A, self.neo_B = None, None
        self.ep_A, self.ep_B = nn.ParameterList(), nn.ParameterList()
        self.sk_A, self.sk_B = nn.ParameterList(), nn.ParameterList()

    def forward(self, x):
        base_out = self.base(x)
        mode, idx = self.controller.mode, self.controller.idx
        if mode == "base":
            return base_out
        h = F.dropout(x.float(), p=0.05, training=self.controller.training_mode)
        if mode == "neocortex" and self.neo_A is not None:
            d = F.linear(F.linear(h, self.neo_A), self.neo_B) * self.scale
            return base_out + d.to(base_out.dtype)
        if mode == "episodic" and idx >= 0:
            d = F.linear(F.linear(h, self.ep_A[idx]), self.ep_B[idx]) * self.scale
            return base_out + d.to(base_out.dtype)
        if mode == "skill" and idx >= 0:
            d = F.linear(F.linear(h, self.sk_A[idx]), self.sk_B[idx]) * self.scale
            return base_out + d.to(base_out.dtype)
        return base_out


class KestrelEngine:
    def __init__(
        self,
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        lora_rank=8,
        lora_alpha=16.0,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        novelty_dist=0.40,
        route_gate_dist=0.25,
    ):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.novelty_dist = novelty_dist
        self.route_gate_dist = route_gate_dist

        print(f"[KestrelEngine v2] Loading {model_id} on {self.device} ({self.dtype})...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=self.dtype).to(self.device)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=self.dtype).to(self.device)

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

        self.controller = _UnifiedController()
        self.lora_layers = []
        for _, module in self.model.named_modules():
            for attr in target_modules:
                if hasattr(module, attr) and isinstance(getattr(module, attr), nn.Linear):
                    wrapped = KestrelUnifiedLoRALinear(getattr(module, attr), self.controller, rank=lora_rank, alpha=lora_alpha)
                    setattr(module, attr, wrapped)
                    self.lora_layers.append(wrapped)

        # Unified Memory Registries
        self.hippocampus_facts = {}   # "world::subject::pred" -> node dict
        self.dirty_worlds = set()
        self.worlds = {}              # world_name -> {"proto", "owner": ("episodic"|"neocortex", idx), "cues"}
        self.skills = []              # list of {"name", "proto", "deps"}

        self.per_adapter_params = sum(lora_rank * (l.in_features + l.out_features) for l in self.lora_layers)
        print(
            f"[KestrelEngine v2] Ready | {len(self.lora_layers)} LoRA layers | "
            f"Rank-{lora_rank} Adapter Cost: +{self.per_adapter_params:,} params\n"
        )

    # --- STATS & EMBEDDINGS ---
    def has_neocortex(self):
        return self.lora_layers[0].neo_A is not None

    def num_episodic(self):
        return len(self.lora_layers[0].ep_A)

    def num_skills(self):
        return len(self.lora_layers[0].sk_A)

    def total_lora_params(self):
        slots = (1 if self.has_neocortex() else 0) + self.num_episodic() + self.num_skills()
        return slots * self.per_adapter_params

    def embed_span(self, text):
        ids = self.tokenizer(text.lower().strip(), return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        with torch.no_grad():
            e = self.model.get_input_embeddings()(ids).float().squeeze(0) - self.emb_mean
            sig = torch.cat([e[0], e[-1], e.mean(dim=0)], dim=0)
            return F.normalize(sig, dim=0)

    def route_world(self, text):
        if not self.worlds:
            return None, ("base", -1), 1.0
        words = content_words(text)
        if not words:
            return None, ("base", -1), 1.0
        spans = list(words) + [f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)]
        q_embs = torch.stack([self.embed_span(sp) for sp in spans], dim=0)

        best_w, best_owner, best_dist = None, ("base", -1), float("inf")
        for w_name, meta in self.worlds.items():
            d = 1.0 - float(torch.matmul(q_embs, meta["proto"].T).max().item())
            if d < best_dist:
                best_dist = d
                best_w = w_name
                best_owner = meta["owner"]
        if best_dist > self.route_gate_dist:
            return None, ("base", -1), best_dist
        return best_w, best_owner, best_dist

    def route_skill(self, text):
        if not self.skills:
            return -1, 1.0
        words = content_words(text)
        if not words:
            return -1, 1.0
        q_embs = torch.stack([self.embed_span(w) for w in words], dim=0)
        best_idx, best_dist = -1, float("inf")
        for i, sk in enumerate(self.skills):
            d = 1.0 - float(torch.matmul(q_embs, sk["proto"].T).max().item())
            if d < best_dist:
                best_dist = d
                best_idx = i
        if best_dist > self.route_gate_dist:
            return -1, best_dist
        return best_idx, best_dist

    # --- CORE GENERATION & TRAINING PRIMITIVES ---
    def _generate(self, prompt, mode, idx, max_new_tokens=32):
        self.controller.mode = mode
        self.controller.idx = idx
        self.controller.training_mode = False
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def _peak_token_free_energy(self, qa_pairs, owner):
        mode, idx = owner
        self.controller.mode = mode
        self.controller.idx = idx
        self.controller.training_mode = False
        peaks = []
        with torch.no_grad():
            for q, a in qa_pairs:
                pref = f"Question: {q}\nAnswer:"
                full = f"{pref} {a}{self.tokenizer.eos_token}"
                p_len = self.tokenizer(pref, return_tensors="pt")["input_ids"].shape[1]
                f_ids = self.tokenizer(full, return_tensors="pt")["input_ids"].to(self.device)
                labels = f_ids.clone()
                labels[:, :p_len] = -100
                logits = self.model(input_ids=f_ids).logits[:, :-1, :].float()
                shift_labels = labels[:, 1:]
                tok_nll = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), shift_labels.reshape(-1), ignore_index=-100, reduction="none"
                )
                valid = tok_nll[shift_labels.reshape(-1) != -100]
                peaks.append(float(valid.max().item()))
        return max(peaks) if peaks else 0.0

    def _train_batched(self, params, mode, idx, pref_tgt_pairs, epochs=50, lr=1.4e-3, stop_loss=0.012, verify_fn=None):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

        raw = []
        for pref, tgt in pref_tgt_pairs:
            full = f"{pref}{tgt}{self.tokenizer.eos_token}"
            p_len = self.tokenizer(pref, return_tensors="pt")["input_ids"].shape[1]
            f_ids = self.tokenizer(full, return_tensors="pt")["input_ids"][0]
            raw.append((f_ids, p_len))

        max_len = max(f_ids.shape[0] for f_ids, _ in raw)
        pad_id = self.tokenizer.pad_token_id
        batch_ids = torch.full((len(raw), max_len), pad_id, dtype=torch.long, device=self.device)
        batch_mask = torch.zeros((len(raw), max_len), dtype=torch.long, device=self.device)
        batch_labels = torch.full((len(raw), max_len), -100, dtype=torch.long, device=self.device)

        for i, (f_ids, p_len) in enumerate(raw):
            L = f_ids.shape[0]
            batch_ids[i, :L] = f_ids.to(self.device)
            batch_mask[i, :L] = 1
            batch_labels[i, p_len:L] = f_ids[p_len:L].to(self.device)

        final_loss = 0.0
        for ep in range(epochs):
            self.controller.mode = mode
            self.controller.idx = idx
            self.controller.training_mode = True
            opt.zero_grad()
            loss = self.model(input_ids=batch_ids, attention_mask=batch_mask, labels=batch_labels).loss
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            final_loss = float(loss.item())

            if final_loss < stop_loss and (ep + 1) >= 8:
                if verify_fn is None or verify_fn():
                    break

        self.controller.training_mode = False
        return ep + 1, final_loss

    # ==========================================================================
    # SUBSYSTEM 1: DECLARATIVE WORLDS (WAKE + HIPPOCAMPAL OVERRIDE + DEEP SLEEP)
    # ==========================================================================
    def wake_fact(self, world, subject, predicate, value, verbose=True):
        w = world.strip().upper()
        key = f"{norm_key(w)}::{norm_key(subject)}::{norm_key(predicate)}"
        val = str(value).strip()
        if key not in self.hippocampus_facts:
            self.hippocampus_facts[key] = {
                "world": w, "subject": subject.strip(), "predicate": predicate.strip(),
                "value": val, "version": 1, "updated_at": utc_now(),
            }
            self.dirty_worlds.add(w)
            if verbose:
                print(f"  [WAKE FACT]  ({w}) {subject} | {predicate} = {val}")
            return "NEW"

        node = self.hippocampus_facts[key]
        if norm_key(node["value"]) == norm_key(val):
            return "SAME"
        old = node["value"]
        node["value"] = val
        node["version"] += 1
        node["updated_at"] = utc_now()
        self.dirty_worlds.add(w)
        if verbose:
            print(f"  [WAKE RECON] ({w}) {subject} | {predicate}: '{old}' -> '{val}' (v{node['version']})")
        return "UPDATED"

    def consolidate_facts(self):
        if not self.dirty_worlds:
            return
        for w in sorted(self.dirty_worlds):
            nodes = [n for n in self.hippocampus_facts.values() if n["world"] == w]
            subjects = sorted({n["subject"] for n in nodes})
            proto_texts = []
            for s in subjects:
                proto_texts.append(s)
                cw = content_words(s)
                if cw:
                    proto_texts.append(cw[0])
            proto = torch.stack([self.embed_span(t) for t in sorted(set(proto_texts))], dim=0)

            qa_pairs, cues, canonical = [], [], []
            for n in nodes:
                s, p, v = n["subject"], n["predicate"], n["value"]
                q1 = f"What is the {p} of {s}?"
                q2 = f"Identify the {p} for {s}."
                a = f"The {p} of {s} is {v}."
                qa_pairs.extend([(q1, a), (q2, a)])
                cues.extend([q1, q2])
                canonical.append((q1, a))

            pt_pairs = [(f"Question: {q}\nAnswer: ", a) for q, a in qa_pairs]

            # Existing world -> Peak-Token Surprise check + In-Place Recon or Hippocampal Patch!
            if w in self.worlds:
                owner = self.worlds[w]["owner"]
                peak = self._peak_token_free_energy(canonical, owner)
                if peak < 2.2:
                    continue
                if owner[0] == "episodic":
                    ep_idx = owner[1]
                    for l in self.lora_layers:
                        l.reset_episodic(ep_idx)
                    action = f"In-place reconsolidated Episodic #{ep_idx}"
                else:
                    # World is inside frozen Neocortex -> spawn fast Hippocampal Override Patch!
                    for l in self.lora_layers:
                        l.add_episodic()
                    ep_idx = self.num_episodic() - 1
                    action = f"Spawned Hippocampal Override Patch Episodic #{ep_idx} (Neocortex stays FROZEN!)"

                params = [p for l in self.lora_layers for p in (l.ep_A[ep_idx], l.ep_B[ep_idx])]
                eps, loss = self._train_batched(params, "episodic", ep_idx, pt_pairs)
                for l in self.lora_layers:
                    l.freeze_episodic(ep_idx)
                self.worlds[w] = {"proto": proto, "owner": ("episodic", ep_idx), "cues": cues}
                print(f"  >>> [FACT RECONSOLIDATION] {w} peak_tok={peak:.2f} -> {action} ({eps} eps, loss={loss:.3f})")
                continue

            # Brand-new world -> Spawn Episodic adapter
            for l in self.lora_layers:
                l.add_episodic()
            ep_idx = self.num_episodic() - 1
            params = [p for l in self.lora_layers for p in (l.ep_A[ep_idx], l.ep_B[ep_idx])]
            eps, loss = self._train_batched(params, "episodic", ep_idx, pt_pairs)
            for l in self.lora_layers:
                l.freeze_episodic(ep_idx)
            self.worlds[w] = {"proto": proto, "owner": ("episodic", ep_idx), "cues": cues}
            print(f"  >>> [EPISODIC NEUROGENESIS] Spawned World `{w}` in Episodic #{ep_idx} ({eps} eps, loss={loss:.3f}) | LoRA: {self.total_lora_params():,}")

        self.dirty_worlds.clear()

    def deep_sleep(self):
        """Self-distill ALL worlds (Neocortex + Episodic patches/new worlds) into ONE fixed Neocortex."""
        if not self.worlds or self.num_episodic() == 0:
            print("  [DEEP SLEEP] No episodic worlds waiting to compress.")
            return

        pre_params = self.total_lora_params()
        pre_ep = self.num_episodic()
        print(f"\n=== [DEEP SLEEP] Compressing {len(self.worlds)} worlds ({pre_ep} episodic) -> 1 Fixed Neocortex ===")

        dreams = []
        verify_cues = []
        for w_name, meta in self.worlds.items():
            mode, idx = meta["owner"]
            for i_q, q in enumerate(meta["cues"]):
                ans = self._generate(f"Question: {q}\nAnswer:", mode, idx, max_new_tokens=28).strip().split("\n")[0].strip()
                dreams.append((f"Question: {q}\nAnswer: ", ans))
                if i_q % 2 == 0:
                    verify_cues.append((q, ans))

        for l in self.lora_layers:
            l.init_or_reset_neocortex()
        neo_params = [p for l in self.lora_layers for p in (l.neo_A, l.neo_B)]

        def _verify_neo():
            for q, ans in verify_cues:
                out = self._generate(f"Question: {q}\nAnswer:", "neocortex", 0, max_new_tokens=28).strip().split("\n")[0]
                if ans.lower() not in out.lower():
                    return False
            return True

        eps, loss = self._train_batched(neo_params, "neocortex", 0, dreams, epochs=75, lr=1.5e-3, verify_fn=_verify_neo)
        for l in self.lora_layers:
            l.freeze_neocortex()
            l.prune_episodic()
        for w_name in self.worlds:
            self.worlds[w_name]["owner"] = ("neocortex", 0)

        print(
            f"  [DEEP SLEEP DONE] Distilled {len(dreams)} self-replayed dreams in {eps} eps (loss={loss:.3f}) | "
            f"Pruned {pre_ep} episodic adapters | LoRA Params: {pre_params:,} -> {self.total_lora_params():,}\n"
        )

    def recall_fact(self, question):
        w_name, owner, dist = self.route_world(question)
        raw = self._generate(f"Question: {question}\nAnswer:", owner[0], owner[1], max_new_tokens=30)
        return raw.strip().split("\n")[0].strip(), w_name, owner, dist

    # ==========================================================================
    # SUBSYSTEM 2: HIERARCHICAL SELF-TEACHING PYTHON TOOLS (0 HUMAN CODE!)
    # ==========================================================================
    def generate_blind_code(self, prompt, func_name, force_idx=None):
        if force_idx is not None:
            idx, dist = force_idx, 0.0
        else:
            idx, dist = self.route_skill(prompt)
        mode = "base" if idx < 0 else "skill"
        raw = self._generate(f"Task: {prompt}\nCode:\n", mode, idx, max_new_tokens=150)
        return extract_python_func(raw, func_name), idx, dist

    def resolve_dependencies(self, deps):
        helper_ns, trace = {}, []
        for dep in deps:
            dep_code, dep_idx, _ = self.generate_blind_code(f"Write the Python function {dep}.", dep)
            if not dep_code:
                raise RuntimeError(f"Could not recall prerequisite `{dep}` from frozen LoRA!")
            ns = {"__builtins__": SAFE_BUILTINS}
            ns.update(helper_ns)
            exec(compile(dep_code, f"<kestrel_dep_{dep}>", "exec"), ns, ns)
            helper_ns[dep] = ns[dep]
            trace.append(f"Skill#{dep_idx}({dep})")
        return helper_ns, trace

    def wake_self_discover(self, func_name, signature, spec, train_tests, helper_ns=None, required_calls=(), max_attempts=24):
        last_err = None
        for attempt in range(1, max_attempts + 1):
            msg = (
                f"Write a short, clean Python function with exact signature `{signature}`.\n"
                f"Specification: {spec}\n"
                f"Output ONLY the Python `def {func_name}(...):` function. No examples, no explanation."
            )
            if last_err and attempt % 2 == 0:
                msg += f"\nPrevious attempt failed check: {last_err}\nFix the issue and output ONLY the corrected function."

            chat = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": "You write concise, bug-free Python functions. Output code only."},
                 {"role": "user", "content": msg}],
                tokenize=False, add_generation_prompt=True,
            )
            self.controller.mode = "base"
            self.controller.idx = -1
            inputs = self.tokenizer(chat, return_tensors="pt").to(self.device)
            do_sample = attempt > 1
            temp = min(0.95, 0.40 + 0.05 * attempt)
            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs, max_new_tokens=160, do_sample=do_sample,
                    temperature=(temp if do_sample else None), top_p=(0.92 if do_sample else None),
                    eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
                )
            raw = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            code = extract_python_func(raw, func_name)
            passed, total, err = verify_code(code, func_name, train_tests, helper_ns=helper_ns, required_calls=required_calls)
            if passed == total:
                print(f"  [WAKE SELF-PLAY] Discovered 100%-verified `{func_name}` on attempt {attempt}/{max_attempts}!")
                for ln in code.split("\n"):
                    print(f"      | {ln}")
                return code
            last_err = err
        raise RuntimeError(f"Self-play failed for `{func_name}`: {last_err}")

    def teach_skill(self, func_name, signature, spec, train_tests, deps=()):
        helper_ns, dep_trace = ({}, [])
        if deps:
            helper_ns, dep_trace = self.resolve_dependencies(deps)
            print(f"  [HIERARCHICAL LINK] Recalled frozen prerequisites: {' + '.join(dep_trace)}")

        proto = self.embed_span(func_name).unsqueeze(0)
        routed, dist = -1, 1.0
        if self.skills:
            routed, dist = min(
                ((i, 1.0 - float(torch.matmul(proto, s["proto"].T).max().item())) for i, s in enumerate(self.skills)),
                key=lambda x: x[1],
            )

        cur_code, _, _ = self.generate_blind_code(
            f"Write the Python function {func_name}.", func_name, force_idx=(routed if dist <= self.novelty_dist else -1)
        )
        passed, total, err = verify_code(cur_code, func_name, train_tests, helper_ns=helper_ns, required_calls=deps)
        if passed == total:
            print(f"  [VERIFIED OK] `{func_name}` already passes {passed}/{total}.")
            return

        verified_code = self.wake_self_discover(func_name, signature, spec, train_tests, helper_ns=helper_ns, required_calls=deps)

        if not self.skills or dist > self.novelty_dist:
            for l in self.lora_layers:
                l.add_skill()
            idx = self.num_skills() - 1
            self.skills.append({"name": func_name, "proto": proto, "deps": tuple(deps)})
            tag = "TIER-2 HIERARCHICAL" if deps else "TIER-1 PRIMITIVE"
            print(f"  >>> [{tag} NEUROGENESIS] Spawned Skill #{idx} (`{func_name}`) | LoRA Params: {self.total_lora_params():,}")
        else:
            idx = routed
            for l in self.lora_layers:
                l.reset_skill(idx)
            self.skills[idx]["deps"] = tuple(deps)
            print(f"  >>> [SKILL RECONSOLIDATION] Rewiring frozen Skill #{idx} (`{func_name}`) in-place (0 bloat | {err})")

        terse_prompts = [
            f"Write the Python function {func_name}.",
            f"Implement {func_name} in Python.",
            f"Define the Python skill {func_name}.",
            f"Code the function named {func_name}.",
            f"Write Python code for {func_name}.",
            f"Implement the Kestrel procedure {func_name}.",
        ]
        pt_pairs = [(f"Task: {q}\nCode:\n", verified_code) for q in terse_prompts]
        params = [p for l in self.lora_layers for p in (l.sk_A[idx], l.sk_B[idx])]

        def _verify_skill():
            c1, _, _ = self.generate_blind_code(f"Write the Python function {func_name}.", func_name, force_idx=idx)
            c2, _, _ = self.generate_blind_code(f"Provide the Python implementation of the skill called {func_name}.", func_name, force_idx=idx)
            ok1 = verify_code(c1, func_name, train_tests, helper_ns=helper_ns, required_calls=deps)[0] == len(train_tests)
            ok2 = verify_code(c2, func_name, train_tests, helper_ns=helper_ns, required_calls=deps)[0] == len(train_tests)
            return ok1 and ok2

        eps, loss = self._train_batched(params, "skill", idx, pt_pairs, stop_loss=0.008, verify_fn=_verify_skill)
        for l in self.lora_layers:
            l.freeze_skill(idx)
        print(f"  [SLEEP DISTILL] Verified & froze `{func_name}` in Skill #{idx} ({eps} eps, loss={loss:.3f})")

    def run_skill(self, skill_name, *args):
        """Blindly recall skill + all frozen dependencies from LoRAs and execute live in sandbox."""
        idx, _ = self.route_skill(skill_name)
        if idx < 0:
            raise ValueError(f"Skill `{skill_name}` not found in Kestrel LoRA memory.")
        sk = self.skills[idx]
        helper_ns, dep_trace = self.resolve_dependencies(sk["deps"]) if sk["deps"] else ({}, [])
        code, _, _ = self.generate_blind_code(f"Provide the Python implementation of the skill called {sk['name']}.", sk["name"], force_idx=idx)
        ns = {"__builtins__": SAFE_BUILTINS}
        ns.update(helper_ns)
        exec(compile(code, f"<kestrel_run_{sk['name']}>", "exec"), ns, ns)
        result = ns[sk["name"]](*args)
        trace = " + ".join(dep_trace + [f"Skill#{idx}({sk['name']})"])
        return result, trace, code

    # ==========================================================================
    # SUBSYSTEM 3: CROSS-MODAL FACT MEMORY -> SELF-TAUGHT TOOL EXECUTION
    # ==========================================================================
    def execute_world_pipeline(self, subject, skill_name):
        """Pull live telemetry from World LoRA (Neocortex/Episodic) and feed into frozen Python Tool."""
        ans_r, w_name, owner, _ = self.recall_fact(f"What is the readings of {subject}?")
        ans_lo, _, _, _ = self.recall_fact(f"What is the lo_bound of {subject}?")
        ans_hi, _, _, _ = self.recall_fact(f"What is the hi_bound of {subject}?")

        m_list = re.search(r"\[[^\]]+\]", ans_r)
        m_lo = re.search(r"-?\d+", ans_lo.split(" is ")[-1])
        m_hi = re.search(r"-?\d+", ans_hi.split(" is ")[-1])
        if not (m_list and m_lo and m_hi):
            raise RuntimeError(f"Could not parse world telemetry: {ans_r!r} | {ans_lo!r} | {ans_hi!r}")

        nums = ast.literal_eval(m_list.group(0))
        lo, hi = int(m_lo.group(0)), int(m_hi.group(0))
        val, skill_trace, _ = self.run_skill(skill_name, nums, lo, hi)
        full_trace = f"{owner[0].upper()}#{owner[1]}({w_name}) -> {skill_trace}"
        return val, (nums, lo, hi), full_trace

    # ==========================================================================
    # PERSISTENCE & LIVE AUTONOMOUS CHAT CONSOLE
    # ==========================================================================
    def save_brain(self, path):
        payload = {
            "has_neo": self.has_neocortex(),
            "num_ep": self.num_episodic(),
            "num_sk": self.num_skills(),
            "lora_state": [
                {
                    "neo_A": l.neo_A.detach().cpu() if l.neo_A is not None else None,
                    "neo_B": l.neo_B.detach().cpu() if l.neo_B is not None else None,
                    "ep_A": [a.detach().cpu() for a in l.ep_A],
                    "ep_B": [b.detach().cpu() for b in l.ep_B],
                    "sk_A": [a.detach().cpu() for a in l.sk_A],
                    "sk_B": [b.detach().cpu() for b in l.sk_B],
                }
                for l in self.lora_layers
            ],
            "hippocampus_facts": self.hippocampus_facts,
            "worlds": {k: {"proto": v["proto"].detach().cpu(), "owner": v["owner"], "cues": v["cues"]} for k, v in self.worlds.items()},
            "skills": [{"name": s["name"], "proto": s["proto"].detach().cpu(), "deps": s["deps"]} for s in self.skills],
        }
        torch.save(payload, path)
        mb = os.path.getsize(path) / (1024 * 1024)
        print(f"[KestrelEngine v2] Saved unified brain -> {path} ({mb:.2f} MB | worlds={list(self.worlds.keys())} | skills={[s['name'] for s in self.skills]})")
        return mb

    def wipe_memory(self):
        for l in self.lora_layers:
            l.clear_all()
        self.hippocampus_facts, self.dirty_worlds, self.worlds, self.skills = {}, set(), {}, []
        self.controller.mode = "base"

    def load_brain(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.wipe_memory()
        for l, st in zip(self.lora_layers, payload["lora_state"]):
            if payload["has_neo"]:
                l.init_or_reset_neocortex()
                with torch.no_grad():
                    l.neo_A.copy_(st["neo_A"].to(self.device))
                    l.neo_B.copy_(st["neo_B"].to(self.device))
                l.freeze_neocortex()
            for i in range(payload["num_ep"]):
                l.add_episodic()
                with torch.no_grad():
                    l.ep_A[i].copy_(st["ep_A"][i].to(self.device))
                    l.ep_B[i].copy_(st["ep_B"][i].to(self.device))
                l.freeze_episodic(i)
            for i in range(payload["num_sk"]):
                l.add_skill()
                with torch.no_grad():
                    l.sk_A[i].copy_(st["sk_A"][i].to(self.device))
                    l.sk_B[i].copy_(st["sk_B"][i].to(self.device))
                l.freeze_skill(i)

        self.hippocampus_facts = payload["hippocampus_facts"]
        self.worlds = {k: {"proto": v["proto"].to(self.device), "owner": tuple(v["owner"]), "cues": v["cues"]} for k, v in payload["worlds"].items()}
        self.skills = [{"name": s["name"], "proto": s["proto"].to(self.device), "deps": tuple(s["deps"])} for s in payload["skills"]]
        print(f"[KestrelEngine v2] Cold-loaded {len(self.worlds)} worlds + {len(self.skills)} skills ({self.total_lora_params():,} params)!")

    def chat(self, user_input):
        txt = user_input.strip()
        if not txt:
            return ""
        low = txt.lower()

        if low == "status":
            neo_w = [w for w, m in self.worlds.items() if m["owner"][0] == "neocortex"]
            ep_w = [w for w, m in self.worlds.items() if m["owner"][0] == "episodic"]
            sks = [f"{s['name']}(deps={list(s['deps'])})" for s in self.skills]
            return f"[STATUS] LoRA Params: {self.total_lora_params():,} | Neocortex Worlds: {neo_w} | Episodic: {ep_w} | Skills: {sks}"

        if low == "sleep":
            self.deep_sleep()
            return "[Kestrel] Deep Sleep finished. Episodic buffer pruned into fixed Neocortex."

        if low.startswith("fact "):
            # Syntax: fact WORLD | Subject | predicate = value
            m = re.match(r"fact\s+([^|]+)\|([^|]+)\|([^=]+)=(.+)", txt, flags=re.IGNORECASE)
            if not m:
                return "Usage: fact WORLD | Subject | predicate = value"
            w, s, p, v = [g.strip() for g in m.groups()]
            self.wake_fact(w, s, p, v)
            self.consolidate_facts()
            return f"[Kestrel] Learned & consolidated ({w.upper()}) {s} | {p} = {v}"

        if low.startswith("run "):
            # Syntax: run pylon([1, 5, 10], 2, 8)
            m = re.match(r"run\s+([a-zA-Z_]\w*)\((.*)\)\s*$", txt, flags=re.IGNORECASE)
            if not m:
                return "Usage: run skill_name(arg1, arg2, ...)"
            sk_name, arg_str = m.group(1), m.group(2).strip()
            parsed = ast.literal_eval(f"({arg_str},)") if arg_str else ()
            val, trace, _ = self.run_skill(sk_name, *parsed)
            return f"[Executed {trace}] {sk_name}({arg_str}) -> {val!r}"

        # Check if user is asking for a learned Python skill's code
        sk_idx, _ = self.route_skill(txt)
        if sk_idx >= 0 and any(k in low for k in ("code", "python", "implement", "function", "def ", "show")):
            sk = self.skills[sk_idx]
            code, _, _ = self.generate_blind_code(txt, sk["name"], force_idx=sk_idx)
            return f"[Skill #{sk_idx} ({sk['name']})]\n{code}"

        # Otherwise blind-route across World Memory (Neocortex/Episodic) or Base LLM (#-1)
        ans, w_name, owner, dist = self.recall_fact(txt)
        tag = "Base LLM #-1" if owner[0] == "base" else f"{owner[0].upper()} #{owner[1]} ({w_name})"
        return f"[{tag} | dist={dist:.2f}] {ans}"

    def interactive_console(self):
        print(
            "\n=== KESTREL-12B LIVE CONTINUAL AGENT ===\n"
            "Commands:\n"
            "  - Ask any question (World facts, general knowledge, or 'show python code for pylon')\n"
            "  - Teach/update fact : fact WORLD | Subject | predicate = value\n"
            "  - Execute frozen tool: run pylon([1, 5, 10], 2, 8)\n"
            "  - Compress memory   : sleep\n"
            "  - Inspect brain     : status   |   Quit: exit\n"
        )
        while True:
            try:
                u = input("You > ").strip()
            except EOFError:
                break
            if u.lower() in ("exit", "quit", "q"):
                print("[Kestrel] Session closed.")
                break
            try:
                print(self.chat(u))
            except Exception as exc:
                print(f"[Error] {exc}")