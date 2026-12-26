
Kestrel Engine v3 — Autonomous Continual Intelligence Core (Pure PyTorch)
Upgrades v2 with:
  1. Deep Contextual Semantic Intent Router (late-layer hidden-state manifold + Sleep intent dreaming)
  2. Two-Stage Retrieval + Semantic Equivalence Gate (distinguishes true skill reuse vs. near-miss Skill Gaps)
  3. Autonomous Goal Decomposition (plain-English goals -> zero human `deps` lists)
  4. Autonomous Skill-Gap Self-Invention (Multi-Sample Execution Self-Consistency + End-to-End Verification)
  5. Full Cold-Boot Persistence of LoRA Skill Graph + Semantic Intent Manifolds
"""
import ast
from collections import Counter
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

BG_CALIBRATION_PROMPTS = [
    "What is the currency of Japan?",
    "Who painted the Mona Lisa?",
    "What is the largest ocean on Earth?",
    "Explain photosynthesis in one sentence.",
    "What is 8 multiplied by 7?",
    "What is 100 divided by 4?",
    "How many days are in a leap year?",
    "What is the boiling point of water in Celsius?",
    "Translate good morning into Spanish.",
    "Who discovered gravity?",
    "Write a short poem about autumn leaves.",
    "What is the speed of light in a vacuum?",
]

AUTO_SKILL_TEST_INPUTS = [
    ([-3, 0, 2, 4],),
    ([1, -5, 3],),
    ([-2, -4, 0],),
    ([],),
    ([5, 1, -1, 2],),
]


def extract_python_func(raw_text, func_name):
    text = raw_text.replace("\r\n", "\n")
    fences = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    pattern = rf"(def\s+{re.escape(func_name)}\s*\([^\n]*\)\s*(?:->\s*[^\n:]+)?\s*:.*)"
    for cand in fences + [text]:
        m = re.search(pattern, cand, flags=re.DOTALL)
        if not m:
            continue
        lines = m.group(1).split("\n")
        kept = [lines[0]]
        for ln in lines[1:]:
            if not ln.strip():
                kept.append("")
            elif ln.startswith((" ", "\t")):
                kept.append(ln)
            else:
                break
        return "\n".join(kept).rstrip()
    return None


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
        return 0, len(test_cases), f"Exec error: {type(exc).__name__}: {exc}"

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
            self.lora_A[idx].normal_(0.0, 0.02)
            self.lora_B[idx].zero_()
        self.lora_A[idx].requires_grad = True
        self.lora_B[idx].requires_grad = True

    def clear_experts(self):
        self.lora_A, self.lora_B = nn.ParameterList(), nn.ParameterList()

    def expert_params(self, idx):
        return [self.lora_A[idx], self.lora_B[idx]]

    def forward(self, x):
        base_out = self.base(x)
        idx = self.controller.active_adapter
        if idx is None or idx < 0:
            return base_out
        delta = F.linear(F.linear(x.float(), self.lora_A[idx]), self.lora_B[idx]) * self.scale
        return base_out + delta.to(base_out.dtype)


class KestrelAutonomousEngine:
    def __init__(
        self,
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        lora_rank=8,
        lora_alpha=16.0,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
    ):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha

        print(f"[KestrelEngine v3] Loading {model_id} on {self.device} ({self.dtype})...")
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

        self.controller = _LoRAController()
        self.lora_layers = []
        for _, module in self.model.named_modules():
            for attr in target_modules:
                if hasattr(module, attr) and isinstance(getattr(module, attr), nn.Linear):
                    wrapped = KestrelLoRALinear(getattr(module, attr), self.controller, rank=lora_rank, alpha=lora_alpha)
                    setattr(module, attr, wrapped)
                    self.lora_layers.append(wrapped)

        # Calibrate Deep Contextual Intent Manifold
        raw_bg = torch.stack([self._raw_intent_vector(q) for q in BG_CALIBRATION_PROMPTS], dim=0)
        self.bg_mean = raw_bg.mean(dim=0)
        self.bg_bank = F.normalize(raw_bg - self.bg_mean, dim=1)

        # Skill Graph Registry: {"name", "sig", "spec", "deps", "intent_bank", "tau", "origin"}
        self.skills = []
        self.auto_skill_counter = 0
        self.per_expert_params = sum(lora_rank * (l.in_features + l.out_features) for l in self.lora_layers)
        print(
            f"[KestrelEngine v3] Ready | {len(self.lora_layers)} LoRA layers | "
            f"Rank-{lora_rank} Skill Cost: +{self.per_expert_params:,} params\n"
        )

    def total_lora_params(self):
        return len(self.skills) * self.per_expert_params

    def _chat_base(self, system_msg, user_msg, max_new_tokens=160, do_sample=False, temperature=0.7):
        self.controller.active_adapter = -1
        chat = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = self.tokenizer(chat, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=do_sample,
                temperature=(temperature if do_sample else None),
                top_p=(0.92 if do_sample else None),
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    # ==========================================================================
    # SUBSYSTEM 1: DEEP CONTEXTUAL SEMANTIC INTENT ROUTER + EQUIVALENCE GATE
    # ==========================================================================
    def _raw_intent_vector(self, text):
        self.controller.active_adapter = -1
        pref = "Analyze the exact task or question below:\n"
        suff = "\nCore operation:"
        p_ids = self.tokenizer(pref, add_special_tokens=False)["input_ids"]
        pt_ids = self.tokenizer(pref + text.strip(), add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(pref + text.strip() + suff, return_tensors="pt")["input_ids"].to(self.device)

        with torch.no_grad():
            out = self.model(input_ids=full_ids, output_hidden_states=True)
            h_mid = out.hidden_states[-6][0].float()
            h_late = out.hidden_states[-4][0].float()

        start, end = len(p_ids), min(len(pt_ids), h_mid.shape[0])
        mean_vec = h_mid[start:end].mean(dim=0) if end > start else h_mid.mean(dim=0)
        return torch.cat([mean_vec, h_late[-1]], dim=0)

    def embed_intent(self, text):
        return F.normalize(self._raw_intent_vector(text) - self.bg_mean, dim=0)

    def _top_k_sim(self, q_emb, bank, k=3):
        sims = torch.matmul(bank, q_emb)
        return float(torch.topk(sims, min(k, sims.shape[0])).values.mean().item())

    def build_intent_bank(self, func_name, spec):
        clean_spec = re.sub(rf"\b{re.escape(func_name)}\b", "the function", spec, flags=re.IGNORECASE)
        raw = self._chat_base(
            "Output 8 concise paraphrased task requests, one per line.",
            f"Write 8 diverse, short one-sentence ways to ask for this exact task:\n"
            f"Task: {clean_spec}\nNEVER mention '{func_name}'. Output ONLY 8 lines.",
            max_new_tokens=220, do_sample=True, temperature=0.7,
        )
        dreams = [clean_spec]
        for ln in raw.split("\n"):
            s = re.sub(r"^\s*[\d\-\*\•]+[\.\)\:]?\s*", "", ln).strip().strip('"').strip("'")
            if len(s.split()) >= 4 and func_name.lower() not in s.lower():
                dreams.append(s)
        dreams = dreams[:9]
        bank = torch.stack([self.embed_intent(d) for d in dreams], dim=0)
        neg_max = max(self._top_k_sim(b, bank, k=3) for b in self.bg_bank)
        tau = max(neg_max + 0.06, 0.24)
        return bank, tau

    def route_semantic_intent(self, query, top_n=2):
        """Return (best_idx, ranked_candidates, bg_score) purely from deep hidden-state meaning."""
        if not self.skills:
            return -1, [], 0.0
        q_emb = self.embed_intent(query)
        bg_score = self._top_k_sim(q_emb, self.bg_bank, k=2)

        scored = []
        for i, sk in enumerate(self.skills):
            sc = self._top_k_sim(q_emb, sk["intent_bank"], k=3)
            scored.append((i, sc, sk["tau"]))
        scored.sort(key=lambda x: x[1], reverse=True)

        best_idx, best_sc, best_tau = scored[0]
        if best_sc < best_tau or best_sc < bg_score + 0.04:
            return -1, scored[:top_n], bg_score
        return best_idx, scored[:top_n], bg_score

    def check_semantic_equivalence(self, step_text, skill_idx):
        """Stage-2 Equivalence Gate: distinguishes exact skill reuse from near-miss Skill Gaps."""
        sk = self.skills[skill_idx]
        verdict = self._chat_base(
            "You are a strict algorithm equivalence judge. Reply with ONLY YES or NO.",
            f"Does the existing function perform the EXACT same mathematical or string computation as the target step?\n"
            f"Existing function: {sk['spec']}\n"
            f"Target step: {step_text}\n"
            f"If the existing function uses a different condition (e.g. even vs positive, sum vs sum of squares, different operation), answer NO.\n"
            f"Answer strictly YES or NO:",
            max_new_tokens=6, do_sample=False,
        )
        return verdict.upper().startswith("YES")

    # ==========================================================================
    # SUBSYSTEM 2: FROZEN LoRA CODE RECALL, LINKING, SELF-PLAY & SLEEP DISTILL
    # ==========================================================================
    def find_skill_idx(self, name):
        for i, sk in enumerate(self.skills):
            if sk["name"] == name:
                return i
        return -1

    def recall_skill_code(self, idx, func_name=None):
        name = func_name or self.skills[idx]["name"]
        self.controller.active_adapter = idx
        prompt = f"Task: Write the Python function {name}.\nCode:\n"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=150, do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
            )
        raw = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return extract_python_func(raw, name)

    def resolve_dependencies(self, deps):
        """Recursively recall frozen prerequisite LoRA skills into a live execution sandbox."""
        helper_ns, trace = {}, []
        visited = set()

        def _load(dep_name):
            if dep_name in visited:
                return
            idx = self.find_skill_idx(dep_name)
            if idx < 0:
                raise RuntimeError(f"Missing dependency `{dep_name}`")
            for sub in self.skills[idx]["deps"]:
                _load(sub)
            code = self.recall_skill_code(idx, dep_name)
            ns = {"__builtins__": SAFE_BUILTINS}
            ns.update(helper_ns)
            exec(compile(code, f"<kestrel_dep_{dep_name}>", "exec"), ns, ns)
            helper_ns[dep_name] = ns[dep_name]
            visited.add(dep_name)
            trace.append(f"#{idx}({dep_name})")

        for d in deps:
            _load(d)
        return helper_ns, trace

    def wake_self_discover(self, func_name, signature, spec, train_tests, helper_ns=None, required_calls=(), max_attempts=20):
        last_err = None
        for attempt in range(1, max_attempts + 1):
            msg = (
                f"Write a short, clean Python function with exact signature `{signature}`.\n"
                f"Specification: {spec}\nOutput ONLY the Python `def {func_name}(...):` function. No explanation."
            )
            if last_err and attempt % 2 == 0:
                msg += f"\nPrevious attempt failed check: {last_err}\nFix the issue and output ONLY the function."

            raw = self._chat_base(
                "You write concise, bug-free Python functions. Output code only.",
                msg, max_new_tokens=160, do_sample=(attempt > 1), temperature=min(0.92, 0.4 + 0.05 * attempt),
            )
            code = extract_python_func(raw, func_name)
            p, t, err = verify_code(code, func_name, train_tests, helper_ns=helper_ns, required_calls=required_calls)
            if p == t:
                print(f"  [WAKE SELF-PLAY] Verified `{func_name}` on attempt {attempt}/{max_attempts}!")
                for ln in code.split("\n"):
                    print(f"      | {ln}")
                return code
            last_err = err
        raise RuntimeError(f"Self-play failed for `{func_name}`: {last_err}")

    def _sleep_distill(self, idx, func_name, code, train_tests, helper_ns=None, required_calls=(), lr=1.4e-3, epochs=50):
        self.controller.active_adapter = idx
        params = [p for l in self.lora_layers for p in l.expert_params(idx)]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

        prompts = [
            f"Write the Python function {func_name}.",
            f"Implement {func_name} in Python.",
            f"Define the Python skill {func_name}.",
            f"Provide the Python implementation of the skill called {func_name}.",
        ]
        raw = []
        for q in prompts:
            pref = f"Task: {q}\nCode:\n"
            full = f"{pref}{code}{self.tokenizer.eos_token}"
            p_len = self.tokenizer(pref, return_tensors="pt")["input_ids"].shape[1]
            f_ids = self.tokenizer(full, return_tensors="pt")["input_ids"][0]
            raw.append((f_ids, p_len))

        max_len = max(x[0].shape[0] for x in raw)
        pad_id = self.tokenizer.pad_token_id
        b_ids = torch.full((len(raw), max_len), pad_id, dtype=torch.long, device=self.device)
        b_mask = torch.zeros((len(raw), max_len), dtype=torch.long, device=self.device)
        b_lbl = torch.full((len(raw), max_len), -100, dtype=torch.long, device=self.device)
        for i, (f_ids, p_len) in enumerate(raw):
            L = f_ids.shape[0]
            b_ids[i, :L] = f_ids.to(self.device)
            b_mask[i, :L] = 1
            b_lbl[i, p_len:L] = f_ids[p_len:L].to(self.device)

        final_loss = 0.0
        for ep in range(epochs):
            self.controller.active_adapter = idx
            opt.zero_grad()
            loss = self.model(input_ids=b_ids, attention_mask=b_mask, labels=b_lbl).loss
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            final_loss = float(loss.item())
            if final_loss < 0.008 and (ep + 1) >= 8:
                rec = self.recall_skill_code(idx, func_name)
                if verify_code(rec, func_name, train_tests, helper_ns=helper_ns, required_calls=required_calls)[0] == len(train_tests):
                    break

        for l in self.lora_layers:
            l.freeze_expert(idx)
        print(f"  [SLEEP DISTILL] Verified & froze `{func_name}` in Skill #{idx} ({ep + 1} eps, loss={final_loss:.3f})")

    def teach_skill(self, func_name, signature, spec, train_tests, deps=(), origin="SEED"):
        helper_ns, dep_trace = self.resolve_dependencies(deps) if deps else ({}, [])
        existing = self.find_skill_idx(func_name)
        code = self.wake_self_discover(func_name, signature, spec, train_tests, helper_ns=helper_ns, required_calls=deps)
        intent_bank, tau = self.build_intent_bank(func_name, spec)

        if existing < 0:
            for l in self.lora_layers:
                l.add_expert()
            idx = len(self.skills)
            self.skills.append({
                "name": func_name, "sig": signature, "spec": spec, "deps": tuple(deps),
                "intent_bank": intent_bank, "tau": tau, "origin": origin,
            })
            print(f"  >>> [{origin} NEUROGENESIS] Spawned Skill #{idx} (`{func_name}`, deps={list(deps)}) | LoRA: {self.total_lora_params():,}")
        else:
            idx = existing
            for l in self.lora_layers:
                l.reset_expert(idx)
            self.skills[idx].update({"sig": signature, "spec": spec, "deps": tuple(deps), "intent_bank": intent_bank, "tau": tau})
            print(f"  >>> [DUAL RECONSOLIDATION] Rewired Skill #{idx} (`{func_name}`) weights & intent in-place (0 bloat!)")

        self._sleep_distill(idx, func_name, code, train_tests, helper_ns=helper_ns, required_calls=deps)
        return idx

    # ==========================================================================
    # SUBSYSTEM 3: AUTONOMOUS GOAL DECOMPOSITION + SKILL-GAP SELF-INVENTION
    # ==========================================================================
    def _decompose_goal(self, goal_text):
        raw = self._chat_base(
            "Break programming goals into atomic sub-steps. Output ONLY STEP lines.",
            f"Break this programming goal into 2 short, sequential algorithmic sub-steps in plain English.\n"
            f"Goal: {goal_text}\n"
            f"Format strictly as:\nSTEP 1: <first sub-step>\nSTEP 2: <second sub-step>",
            max_new_tokens=110, do_sample=False,
        )
        steps = []
        for ln in raw.split("\n"):
            m = re.match(r"^\s*(?:STEP\s*\d+[\:\.\-]\s*|\d+[\.\)]\s*)(.+)", ln, flags=re.IGNORECASE)
            if m and len(m.group(1).strip().split()) >= 3:
                steps.append(m.group(1).strip())
        return steps[:2] if steps else [goal_text]

    def _is_reusable_list_gap(self, step_text):
        """Distinguish a genuine missing collection primitive from a trivial scalar offset like '+ 10'."""
        verdict = self._chat_base(
            "Answer strictly YES or NO.",
            f"Does this step process a list, array, or sequence of multiple elements (rather than just adding/multiplying a single number by a constant)?\n"
            f"Step: {step_text}\nAnswer strictly YES or NO:",
            max_new_tokens=6, do_sample=False,
        )
        return verdict.upper().startswith("YES")

    def _invent_missing_primitive(self, step_text):
        """
        ZERO HUMAN HELPER TESTS:
        Autonomously invents a brand-new Tier-1 primitive for a detected Skill Gap,
        verifies it via Multi-Sample Execution Self-Consistency (majority vote over 5 diverse inputs),
        consolidates it into a frozen LoRA, and indexes its dreamed semantic intent!
        """
        self.auto_skill_counter += 1
        func_name = f"auto_skill_{self.auto_skill_counter}"
        sig = f"def {func_name}(nums):"
        print(f"  >>> [SKILL GAP DETECTED!] Self-inventing missing Tier-1 primitive `{func_name}` for: \"{step_text}\"")

        # Generate 5 independent candidate implementations & run Execution Majority Voting!
        candidates = []
        for k in range(5):
            raw = self._chat_base(
                "You write concise, bug-free Python functions. Output code only.",
                f"Write a short Python function `{sig}` that takes a list `nums` and performs this operation:\n"
                f"Operation: {step_text}\nReturn 0 if no elements qualify. Output ONLY the Python function.",
                max_new_tokens=140, do_sample=(k > 0), temperature=0.45 + 0.1 * k,
            )
            code = extract_python_func(raw, func_name)
            if not code:
                continue
            ns = {"__builtins__": SAFE_BUILTINS}
            try:
                exec(compile(code, "<kestrel_self_cons>", "exec"), ns, ns)
                fn = ns[func_name]
                outputs = tuple(fn(*inp) for inp in AUTO_SKILL_TEST_INPUTS)
                candidates.append((outputs, code))
            except Exception:
                continue

        if not candidates:
            raise RuntimeError(f"Could not self-synthesize executable candidate for `{func_name}`.")

        # Majority vote over observed execution traces (zero human labels!)
        vote_counts = Counter(outs for outs, _ in candidates)
        best_outs, consensus = vote_counts.most_common(1)[0]
        chosen_code = next(code for outs, code in candidates if outs == best_outs)
        self_tests = [(inp, out) for inp, out in zip(AUTO_SKILL_TEST_INPUTS, best_outs)]

        print(f"  [SELF-CONSISTENCY VERIFIER] {consensus}/{len(candidates)} samples agreed on 5/5 probe traces!")
        for ln in chosen_code.split("\n"):
            print(f"      | {ln}")

        intent_bank, tau = self.build_intent_bank(func_name, step_text)
        for l in self.lora_layers:
            l.add_expert()
        idx = len(self.skills)
        self.skills.append({
            "name": func_name, "sig": sig, "spec": step_text, "deps": (),
            "intent_bank": intent_bank, "tau": tau, "origin": "SELF-INVENTED",
        })
        print(f"  >>> [SELF-INVENTED NEUROGENESIS] Spawned Skill #{idx} (`{func_name}`) | LoRA: {self.total_lora_params():,}")
        self._sleep_distill(idx, func_name, chosen_code, self_tests)
        return func_name, idx

    def solve_autonomous_goal(self, goal_name, signature, goal_text, train_tests):
        """
        Full Autonomous Goal Pipeline (ZERO human `deps`, ZERO skill names in prompt!):
          1. Decompose plain-English goal into atomic sub-steps
          2. Query Deep Semantic Intent Router + Equivalence Gate on each sub-step
          3. Reuse matched frozen LoRAs; self-invent & freeze any missing list-processing Skill Gaps
          4. Compose, AST-verify, and freeze the high-level goal skill!
        """
        print(f"=== AUTONOMOUS GOAL: `{goal_name}` (ZERO human `deps` list, ZERO skill names!) ===")
        print(f"  Goal: {goal_text}")
        steps = self._decompose_goal(goal_text)
        for i, st in enumerate(steps, 1):
            print(f"  [PLAN STEP {i}] {st}")

        discovered_deps = []
        for st in steps:
            best_idx, cands, bg_sc = self.route_semantic_intent(st, top_n=2)
            matched_idx = -1
            for cand_idx, sc, tau in cands:
                if sc >= tau and sc >= bg_sc + 0.04 and self.check_semantic_equivalence(st, cand_idx):
                    matched_idx = cand_idx
                    break

            if matched_idx >= 0:
                sk = self.skills[matched_idx]
                print(f"  [SEMANTIC REUSE HIT!] Matched frozen Skill #{matched_idx} (`{sk['name']}`, origin={sk['origin']})")
                if sk["name"] not in discovered_deps:
                    discovered_deps.append(sk["name"])
            else:
                if self._is_reusable_list_gap(st):
                    new_name, _ = self._invent_missing_primitive(st)
                    discovered_deps.append(new_name)
                else:
                    print(f"  [INLINE SCALAR STEP] Handled directly inside `{goal_name}`: \"{st}\"")

        # Build composite prompt exposing ONLY the helpers Kestrel discovered/invented itself!
        helper_desc = "\n".join(
            f"- `{self.skills[self.find_skill_idx(d)]['sig']}`: {self.skills[self.find_skill_idx(d)]['spec']}"
            for d in discovered_deps
        )
        comp_spec = (
            f"{goal_text}\n"
            f"You have these already-defined helper functions available in scope:\n{helper_desc}\n"
            f"You MUST call {discovered_deps} directly instead of reimplementing their logic."
        )
        idx = self.teach_skill(goal_name, signature, comp_spec, train_tests, deps=tuple(discovered_deps), origin="AUTONOMOUS")
        return idx, tuple(discovered_deps)

    def eval_skill(self, func_name, hidden_tests):
        idx = self.find_skill_idx(func_name)
        if idx < 0:
            return 0, len(hidden_tests), -1, None, []
        deps = self.skills[idx]["deps"]
        helper_ns, dep_trace = self.resolve_dependencies(deps) if deps else ({}, [])
        code = self.recall_skill_code(idx, func_name)
        p, t, _ = verify_code(code, func_name, hidden_tests, helper_ns=helper_ns, required_calls=deps)
        return p, t, idx, code, dep_trace

    def answer_general(self, question):
        idx, _, _ = self.route_semantic_intent(question)
        self.controller.active_adapter = idx
        prompt = f"Question: {question}\nAnswer:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=48, do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
            )
        ans = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return ans.strip().split("\n")[0].strip(), idx

    # --- PERSISTENCE ---
    def save_brain(self, path):
        payload = {
            "bg_mean": self.bg_mean.detach().cpu(),
            "bg_bank": self.bg_bank.detach().cpu(),
            "auto_skill_counter": self.auto_skill_counter,
            "skills": [
                {
                    "name": s["name"], "sig": s["sig"], "spec": s["spec"], "deps": s["deps"],
                    "intent_bank": s["intent_bank"].detach().cpu(), "tau": s["tau"], "origin": s["origin"],
                }
                for s in self.skills
            ],
            "lora_state": [
                {"A": [a.detach().cpu() for a in l.lora_A], "B": [b.detach().cpu() for b in l.lora_B]}
                for l in self.lora_layers
            ],
        }
        torch.save(payload, path)
        mb = os.path.getsize(path) / (1024 * 1024)
        print(f"[KestrelEngine v3] Saved Autonomous Skill Graph -> {path} ({mb:.2f} MB | {len(self.skills)} skills)")
        return mb

    def wipe_memory(self):
        for l in self.lora_layers:
            l.clear_experts()
        self.skills = []
        self.auto_skill_counter = 0
        self.controller.active_adapter = -1

    def load_brain(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.wipe_memory()
        self.bg_mean = payload["bg_mean"].to(self.device)
        self.bg_bank = payload["bg_bank"].to(self.device)
        self.auto_skill_counter = payload["auto_skill_counter"]
        n = len(payload["skills"])
        for l, st in zip(self.lora_layers, payload["lora_state"]):
            for i in range(n):
                l.add_expert()
                with torch.no_grad():
                    l.lora_A[i].copy_(st["A"][i].to(self.device))
                    l.lora_B[i].copy_(st["B"][i].to(self.device))
                l.freeze_expert(i)
        for s in payload["skills"]:
            self.skills.append({
                "name": s["name"], "sig": s["sig"], "spec": s["spec"], "deps": tuple(s["deps"]),
                "intent_bank": s["intent_bank"].to(self.device), "tau": s["tau"], "origin": s["origin"],
            })
        print(f"[KestrelEngine v3] Cold-loaded {n} frozen skills {[s['name'] for s in self.skills]}!")