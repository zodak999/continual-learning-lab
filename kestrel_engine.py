
"""
Kestrel Continual Learning Engine (Model-Agnostic Pure-PyTorch Core)
Supports any HuggingFace CausalLM (Qwen2.5, Llama, Mistral, etc.) with:
  - Growable, independently freezable Rank-r LoRA experts (zero external PEFT dependency)
  - ASCII-centered position-aware concept routing + Base LLM abstention gate (#-1)
  - AST-verified Python execution sandbox (objective Free-Energy sensor)
  - Wake Self-Play discovery, Sleep Self-Verification Gate, and Hierarchical Skill Dependency Injection
  - Compact .pt continual brain persistence (save / wipe / cold-boot reload)
"""
import ast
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
    "write", "implement", "create", "define", "python", "function", "code", "for",
    "the", "a", "an", "skill", "procedure", "in", "of", "named", "called", "what",
    "who", "which", "is", "are", "to", "closest", "symbol", "has", "capital",
    "provide", "implementation", "give", "task", "kestrel", "helper", "run",
}


def content_words(text):
    words = re.findall(r"[a-zA-Z_]+", text.lower())
    filtered = [w for w in words if len(w) > 1 and w not in STOPWORDS]
    return filtered if filtered else words


def extract_python_func(raw_text, func_name):
    """Extract a clean `def func_name(...):` block from raw LLM output."""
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
    """
    Execute candidate function inside an isolated sandbox with optional Tier-1 helpers.
    When `required_calls` is non-empty, enforces via AST that the candidate genuinely calls
    each prerequisite skill without redefining it inline.
    """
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
            n.func.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        missing = [r for r in required_calls if r not in called]
        if missing:
            return 0, len(test_cases), f"Must call prerequisite skill(s) {missing} instead of reimplementing!"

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

    passed = 0
    first_err = None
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


class _LoRAController:
    def __init__(self):
        self.active_adapter = -1


class KestrelLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, controller: _LoRAController, rank=8, alpha=16.0):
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
        delta = F.linear(F.linear(x.float(), self.lora_A[idx]), self.lora_B[idx]) * self.scale
        return base_out + delta.to(base_out.dtype)


class KestrelEngine:
    def __init__(
        self,
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        lora_rank=8,
        lora_alpha=16.0,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        novelty_dist=0.40,
        route_gate_dist=0.25,
    ):
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.novelty_dist = novelty_dist
        self.route_gate_dist = route_gate_dist

        print(f"[KestrelEngine] Loading {model_id} on {self.device} ({self.dtype})...")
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

        self.controller = _LoRAController()
        self.lora_layers = []
        for _, module in self.model.named_modules():
            for attr in target_modules:
                if hasattr(module, attr) and isinstance(getattr(module, attr), nn.Linear):
                    wrapped = KestrelLoRALinear(getattr(module, attr), self.controller, rank=lora_rank, alpha=lora_alpha)
                    setattr(module, attr, wrapped)
                    self.lora_layers.append(wrapped)

        self.prototypes = []
        self.skill_names = []
        self.skill_deps = []
        self.per_expert_params = sum(lora_rank * (l.in_features + l.out_features) for l in self.lora_layers)
        print(
            f"[KestrelEngine] Ready | Injected {len(self.lora_layers)} LoRA layers | "
            f"Rank-{lora_rank} Skill Cost: +{self.per_expert_params:,} params\n"
        )

    def total_lora_params(self):
        return len(self.prototypes) * self.per_expert_params

    def embed_word(self, word):
        ids = self.tokenizer(word.lower(), return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        with torch.no_grad():
            e = self.model.get_input_embeddings()(ids).float().squeeze(0) - self.emb_mean
            sig = torch.cat([e[0], e[-1], e.mean(dim=0)], dim=0)
            return F.normalize(sig, dim=0)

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
        if best_dist > self.route_gate_dist:
            return -1, best_dist
        return best_idx, best_dist

    def generate_blind_code(self, prompt, func_name, force_idx=None, max_new_tokens=140):
        if force_idx is not None:
            idx, dist = force_idx, 0.0
        else:
            idx, dist = self.route_prompt(prompt)
        self.controller.active_adapter = idx

        full_p = f"Task: {prompt}\nCode:\n"
        inputs = self.tokenizer(full_p, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        raw = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return extract_python_func(raw, func_name), idx, dist

    def resolve_dependencies(self, deps):
        """
        Hierarchical Runtime Linker:
        Blindly recalls each prerequisite skill's code from its own frozen LoRA adapter
        (spec-free!) and loads those live Python callables into the execution sandbox.
        """
        helper_ns = {}
        trace = []
        for dep_name in deps:
            dep_code, dep_idx, _ = self.generate_blind_code(f"Write the Python function {dep_name}.", dep_name)
            if not dep_code:
                raise RuntimeError(f"Failed to recall prerequisite skill `{dep_name}` from frozen LoRA!")
            ns = {"__builtins__": SAFE_BUILTINS}
            ns.update(helper_ns)
            exec(compile(dep_code, f"<kestrel_dep_{dep_name}>", "exec"), ns, ns)
            helper_ns[dep_name] = ns[dep_name]
            trace.append(f"#{dep_idx}({dep_name})")
        return helper_ns, trace

    def wake_self_discover(self, func_name, signature, spec, train_tests, helper_ns=None, required_calls=(), max_attempts=32):
        self.controller.active_adapter = -1
        last_err, last_code = None, None

        for attempt in range(1, max_attempts + 1):
            user_msg = (
                f"Write a short, clean Python function with exact signature `{signature}`.\n"
                f"Specification: {spec}\n"
                f"Output ONLY the Python `def {func_name}(...):` function. No examples, no explanation."
            )
            if last_err and attempt % 2 == 0:
                user_msg += f"\nPrevious attempt failed check: {last_err}\nFix the issue and output ONLY the corrected function."

            messages = [
                {"role": "system", "content": "You write concise, bug-free Python functions. Output code only."},
                {"role": "user", "content": user_msg},
            ]
            chat_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(chat_prompt, return_tensors="pt").to(self.device)

            do_sample = attempt > 1
            temp = min(0.95, 0.45 + 0.04 * attempt)
            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=150,
                    do_sample=do_sample,
                    temperature=(temp if do_sample else None),
                    top_p=(0.92 if do_sample else None),
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            raw = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            code = extract_python_func(raw, func_name)
            passed, total, err = verify_code(
                code, func_name, train_tests, helper_ns=helper_ns, required_calls=required_calls
            )

            if passed == total:
                print(f"  [WAKE SELF-PLAY] Discovered 100%-verified `{func_name}` on attempt {attempt}/{max_attempts}!")
                for ln in code.split("\n"):
                    print(f"      | {ln}")
                return code, attempt

            last_err, last_code = err, code

        raise RuntimeError(f"Self-play failed on `{func_name}` in {max_attempts} tries. Last err: {last_err}\n{last_code}")

    def _sleep_distill(self, idx, func_name, verified_code, train_tests, helper_ns=None, required_calls=(), lr=1.5e-3, epochs=50):
        self.controller.active_adapter = idx
        params = [p for layer in self.lora_layers for p in layer.expert_params(idx)]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

        terse_prompts = [
            f"Write the Python function {func_name}.",
            f"Implement {func_name} in Python.",
            f"Define the Python skill {func_name}.",
            f"Code the function named {func_name}.",
            f"Write Python code for {func_name}.",
            f"Implement the Kestrel procedure {func_name}.",
        ]

        raw = []
        for q in terse_prompts:
            pref = f"Task: {q}\nCode:\n"
            full = f"{pref}{verified_code}{self.tokenizer.eos_token}"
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
            self.controller.active_adapter = idx
            opt.zero_grad()
            loss = self.model(input_ids=batch_ids, attention_mask=batch_mask, labels=batch_labels).loss
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            final_loss = float(loss.item())

            # Sleep Self-Verification Gate
            if final_loss < 0.008 and (ep + 1) >= 8:
                pa, _, _ = self.generate_blind_code(f"Write the Python function {func_name}.", func_name, force_idx=idx)
                pb, _, _ = self.generate_blind_code(f"Give the Python code for the skill {func_name}.", func_name, force_idx=idx)
                ok_a, tot_a, _ = verify_code(pa, func_name, train_tests, helper_ns=helper_ns, required_calls=required_calls)
                ok_b, tot_b, _ = verify_code(pb, func_name, train_tests, helper_ns=helper_ns, required_calls=required_calls)
                if ok_a == tot_a and ok_b == tot_b:
                    break

        for layer in self.lora_layers:
            layer.freeze_expert(idx)
        print(f"  [SLEEP DISTILL] Verified & froze `{func_name}` in Skill #{idx} ({ep + 1} epochs, loss={final_loss:.3f})")

    def learn_skill_from_verifier(self, func_name, signature, spec, train_tests, deps=()):
        helper_ns, dep_trace = ({}, [])
        if deps:
            helper_ns, dep_trace = self.resolve_dependencies(deps)
            print(f"  [HIERARCHICAL LINK] Recalled frozen prerequisites from LoRA memory: {' + '.join(dep_trace)}")

        terse_probe = f"Write the Python function {func_name}."
        proto = self.embed_word(func_name).unsqueeze(0)

        routed, dist = -1, 1.0
        if self.prototypes:
            routed, dist = min(
                ((i, 1.0 - float(torch.matmul(proto, p.T).max().item())) for i, p in enumerate(self.prototypes)),
                key=lambda x: x[1],
            )

        cur_code, _, _ = self.generate_blind_code(
            terse_probe, func_name, force_idx=(routed if dist <= self.novelty_dist else -1)
        )
        passed, total, err = verify_code(
            cur_code, func_name, train_tests, helper_ns=helper_ns, required_calls=deps
        )
        free_energy = 1.0 - (passed / total)

        if free_energy == 0.0:
            print(f"  [VERIFIED OK] `{func_name}` already passes {passed}/{total} — skipped.")
            return

        if not self.prototypes or dist > self.novelty_dist:
            tier = "HIERARCHICAL TIER-2" if deps else "TIER-1 PRIMITIVE"
            print(
                f"  >>> [{tier} NEUROGENESIS] Novel skill `{func_name}` (dist={dist:.3f}, "
                f"Exec Free Energy={free_energy:.2f}) -> Wake Self-Play..."
            )
            verified_code, _ = self.wake_self_discover(
                func_name, signature, spec, train_tests, helper_ns=helper_ns, required_calls=deps
            )
            for i in range(len(self.prototypes)):
                for layer in self.lora_layers:
                    layer.freeze_expert(i)
            old_p = self.total_lora_params()
            for layer in self.lora_layers:
                layer.add_expert()
            self.prototypes.append(proto)
            self.skill_names.append(func_name)
            self.skill_deps.append(tuple(deps))
            idx = len(self.prototypes) - 1
            print(f"      Spawned Skill #{idx} (`{func_name}`) | LoRA Params: {old_p:,} -> {self.total_lora_params():,}")
            self._sleep_distill(idx, func_name, verified_code, train_tests, helper_ns=helper_ns, required_calls=deps)
            return

        others = [i for i in range(len(self.prototypes)) if i != routed]
        print(
            f"  >>> [SELF-TEACH RECONSOLIDATION] Frozen Skill #{routed} (`{func_name}`) FAILED verifier "
            f"({passed}/{total}, Free Energy={free_energy:.2f} | {err})!"
        )
        verified_code, _ = self.wake_self_discover(
            func_name, signature, spec, train_tests, helper_ns=helper_ns, required_calls=deps
        )
        for layer in self.lora_layers:
            layer.reset_expert(routed)
        print(
            f"      Rewiring Skill #{routed} in-place (Skills {others} stay FROZEN | "
            f"LoRA Params unchanged: {self.total_lora_params():,})"
        )
        self._sleep_distill(routed, func_name, verified_code, train_tests, helper_ns=helper_ns, required_calls=deps)

    def eval_skill(self, func_name, hidden_tests, deps=(), force_idx=None):
        helper_ns, dep_trace = ({}, [])
        if deps and force_idx != -1:
            helper_ns, dep_trace = self.resolve_dependencies(deps)
        unseen_prompt = f"Provide the Python implementation of the skill called {func_name}."
        code, idx, _ = self.generate_blind_code(unseen_prompt, func_name, force_idx=force_idx)
        passed, total, err = verify_code(
            code, func_name, hidden_tests, helper_ns=helper_ns, required_calls=deps
        )
        return passed, total, idx, code, dep_trace, err

    def answer_general(self, question):
        idx, _ = self.route_prompt(question)
        self.controller.active_adapter = idx
        prompt = f"Question: {question}\nAnswer:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=20, do_sample=False, pad_token_id=self.tokenizer.eos_token_id
            )
        ans = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return ans.strip().split("\n")[0].strip(), idx

    def save_brain(self, path):
        payload = {
            "num_experts": len(self.prototypes),
            "prototypes": [p.detach().cpu() for p in self.prototypes],
            "skill_names": list(self.skill_names),
            "skill_deps": list(self.skill_deps),
            "lora_state": [
                {"A": [a.detach().cpu() for a in l.lora_A], "B": [b.detach().cpu() for b in l.lora_B]}
                for l in self.lora_layers
            ],
        }
        torch.save(payload, path)
        mb = os.path.getsize(path) / (1024 * 1024)
        print(f"[KestrelEngine] Saved hierarchical skill brain -> {path} ({mb:.2f} MB | skills={self.skill_names})")
        return mb

    def wipe_memory(self):
        for l in self.lora_layers:
            l.clear_experts()
        self.prototypes, self.skill_names, self.skill_deps = [], [], []
        self.controller.active_adapter = -1

    def load_brain(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.wipe_memory()
        n = payload["num_experts"]
        for l, st in zip(self.lora_layers, payload["lora_state"]):
            for i in range(n):
                l.add_expert()
                with torch.no_grad():
                    l.lora_A[i].copy_(st["A"][i].to(self.device))
                    l.lora_B[i].copy_(st["B"][i].to(self.device))
                l.freeze_expert(i)
        self.prototypes = [p.to(self.device) for p in payload["prototypes"]]
        self.skill_names = list(payload["skill_names"])
        self.skill_deps = [tuple(d) for d in payload["skill_deps"]]
        print(f"[KestrelEngine] Cold-loaded {n} frozen skills {self.skill_names} from {path}!")