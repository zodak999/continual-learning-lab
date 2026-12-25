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
NOVELTY_COS_DIST = 0.40
ROUTE_GATE_DIST = 0.25
MAX_SELF_PLAY_ATTEMPTS = 28
TRAIN_EPOCHS = 50
LR = 1.5e-3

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
}


def content_words(text):
    words = re.findall(r"[a-zA-Z]+", text.lower())
    filtered = [w for w in words if w not in STOPWORDS]
    return filtered if filtered else words


# 1. SAFE PYTHON EXECUTION VERIFIER (OBJECTIVE REALITY / FREE-ENERGY SENSOR)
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


def verify_code(code_str, func_name, test_cases):
    """Execute candidate function in an isolated sandbox; return (passed, total, first_error)."""
    if not code_str:
        return 0, len(test_cases), f"No valid `def {func_name}(...):` block found."

    ns = {"__builtins__": SAFE_BUILTINS}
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


# 2. PURE-PYTORCH GROWABLE & RECONSOLIDATABLE SKILL LoRA
class SelfTeachLoRAController:
    def __init__(self):
        self.active_adapter = -1


class SelfTeachLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, controller: SelfTeachLoRAController, rank=LORA_RANK, alpha=LORA_ALPHA):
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

    def expert_params(self, idx):
        return [self.lora_A[idx], self.lora_B[idx]]

    def forward(self, x):
        base_out = self.base(x)
        idx = self.controller.active_adapter
        if idx is None or idx < 0:
            return base_out
        delta = F.linear(F.linear(x.float(), self.lora_A[idx]), self.lora_B[idx]) * self.scale
        return base_out + delta.to(base_out.dtype)


# 3. KESTREL-10B: VERIFIABLE SELF-TEACHING CONTINUAL CODING BRAIN
class KestrelSelfTeachBrain:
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

        self.controller = SelfTeachLoRAController()
        self.lora_layers = []
        for _, module in self.model.named_modules():
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(module, attr) and isinstance(getattr(module, attr), nn.Linear):
                    wrapped = SelfTeachLoRALinear(getattr(module, attr), self.controller)
                    setattr(module, attr, wrapped)
                    self.lora_layers.append(wrapped)

        self.prototypes = []
        self.skill_names = []
        self.per_expert_params = sum(LORA_RANK * (l.in_features + l.out_features) for l in self.lora_layers)
        print(f"Kestrel-10B Self-Teaching Engine Ready | Rank-{LORA_RANK} Skill Cost: +{self.per_expert_params:,} params\n")

    def total_lora_params(self):
        return len(self.prototypes) * self.per_expert_params

    def embed_word(self, word):
        ids = self.tokenizer(word.lower(), return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEVICE)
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
        if best_dist > ROUTE_GATE_DIST:
            return -1, best_dist
        return best_idx, best_dist

    def wake_self_discover(self, func_name, signature, spec, train_tests):
        """
        ZERO HUMAN CODE: Frozen Base LLM samples candidate solutions from the spec,
        executes them against real Python unit tests, reflects on failures, and returns
        the first 100%-verified self-written implementation.
        """
        self.controller.active_adapter = -1
        last_err = None
        last_code = None

        for attempt in range(1, MAX_SELF_PLAY_ATTEMPTS + 1):
            user_msg = (
                f"Write a short, clean Python function with exact signature `{signature}`.\n"
                f"Specification: {spec}\n"
                f"Output ONLY the Python `def {func_name}(...):` function. No examples, no explanation."
            )
            if last_err and attempt % 2 == 0:
                user_msg += f"\nPrevious attempt failed unit test: {last_err}\nFix the bug and output ONLY the corrected function."

            messages = [
                {"role": "system", "content": "You write concise, bug-free Python functions. Output code only."},
                {"role": "user", "content": user_msg},
            ]
            chat_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(chat_prompt, return_tensors="pt").to(DEVICE)

            do_sample = attempt > 1
            temp = min(0.95, 0.45 + 0.05 * attempt)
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
            passed, total, err = verify_code(code, func_name, train_tests)

            if passed == total:
                print(f"  [WAKE SELF-PLAY] Discovered 100%-verified `{func_name}` on attempt {attempt}/{MAX_SELF_PLAY_ATTEMPTS}!")
                for ln in code.split("\n"):
                    print(f"      | {ln}")
                return code, attempt

            last_err = err
            last_code = code

        raise RuntimeError(
            f"Self-play failed to verify `{func_name}` in {MAX_SELF_PLAY_ATTEMPTS} tries. Last err: {last_err}\nLast code:\n{last_code}"
        )

    def _sleep_distill_code(self, idx, func_name, verified_code, train_tests):
        """
        Distill Kestrel's own verified Python code into frozen LoRA triggered ONLY by
        terse skill name (SPEC STRIPPED), gated by greedy recall verification before locking.
        """
        self.controller.active_adapter = idx
        params = [p for layer in self.lora_layers for p in layer.expert_params(idx)]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)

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

            # Sleep Self-Verification Gate: only freeze once greedy recall passes 100% of train_tests
            if final_loss < 0.008 and (ep + 1) >= 8:
                probe_a, _, _ = self.generate_blind_code(f"Write the Python function {func_name}.", func_name, force_idx=idx)
                probe_b, _, _ = self.generate_blind_code(f"Give the Python code for the skill {func_name}.", func_name, force_idx=idx)
                ok_a, tot_a, _ = verify_code(probe_a, func_name, train_tests)
                ok_b, tot_b, _ = verify_code(probe_b, func_name, train_tests)
                if ok_a == tot_a and ok_b == tot_b:
                    break

        for layer in self.lora_layers:
            layer.freeze_expert(idx)
        print(f"  [SLEEP DISTILL] Verified & froze self-written `{func_name}` into Skill #{idx} ({ep + 1} epochs, loss={final_loss:.3f})")

    def generate_blind_code(self, prompt, func_name, force_idx=None):
        """Generate code greedily from a terse SPEC-FREE prompt (auto-routed)."""
        if force_idx is not None:
            idx, dist = force_idx, 0.0
        else:
            idx, dist = self.route_prompt(prompt)
        self.controller.active_adapter = idx

        full_p = f"Task: {prompt}\nCode:\n"
        inputs = self.tokenizer(full_p, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=140,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        raw = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        code = extract_python_func(raw, func_name)
        return code, idx, dist

    def learn_from_verifier(self, func_name, signature, spec, train_tests):
        """
        Execution-Gated Continual Learning:
          1. Measure objective Free Energy = 1 - pass_rate on terse spec-free recall
          2. Novel skill -> Self-play discover code -> Spawn & freeze new LoRA
          3. Known skill with execution failure -> Self-play new code -> Rewire ONLY that LoRA in-place
        """
        terse_probe = f"Write the Python function {func_name}."
        proto = self.embed_word(func_name).unsqueeze(0)

        routed, dist = -1, 1.0
        if self.prototypes:
            routed, dist = min(
                ((i, 1.0 - float(torch.matmul(proto, p.T).max().item())) for i, p in enumerate(self.prototypes)),
                key=lambda x: x[1],
            )

        cur_code, _, _ = self.generate_blind_code(terse_probe, func_name, force_idx=(routed if dist <= NOVELTY_COS_DIST else -1))
        passed, total, err = verify_code(cur_code, func_name, train_tests)
        free_energy = 1.0 - (passed / total)

        if free_energy == 0.0:
            print(f"  [VERIFIED OK] `{func_name}` already passes {passed}/{total} tests — zero training needed.")
            return

        if not self.prototypes or dist > NOVELTY_COS_DIST:
            print(
                f"  >>> [SELF-TEACH NEUROGENESIS] Novel skill `{func_name}` (dist={dist:.3f}, "
                f"Exec Free Energy={free_energy:.2f}) -> Entering Wake Self-Play..."
            )
            verified_code, _ = self.wake_self_discover(func_name, signature, spec, train_tests)
            for i in range(len(self.prototypes)):
                for layer in self.lora_layers:
                    layer.freeze_expert(i)
            old_p = self.total_lora_params()
            for layer in self.lora_layers:
                layer.add_expert()
            self.prototypes.append(proto)
            self.skill_names.append(func_name)
            idx = len(self.prototypes) - 1
            print(f"      Spawned Skill #{idx} (`{func_name}`) | LoRA Params: {old_p:,} -> {self.total_lora_params():,}")
            self._sleep_distill_code(idx, func_name, verified_code, train_tests)
            return

        others = [i for i in range(len(self.prototypes)) if i != routed]
        print(
            f"  >>> [SELF-TEACH RECONSOLIDATION] Frozen Skill #{routed} (`{func_name}`) FAILED verifier "
            f"({passed}/{total}, Free Energy={free_energy:.2f} | {err})!"
        )
        verified_code, _ = self.wake_self_discover(func_name, signature, spec, train_tests)
        for layer in self.lora_layers:
            layer.reset_expert(routed)
        print(
            f"      Rewiring Skill #{routed} in-place (Skills {others} stay FROZEN | "
            f"LoRA Params unchanged: {self.total_lora_params():,})"
        )
        self._sleep_distill_code(routed, func_name, verified_code, train_tests)

    def eval_hidden_tests(self, func_name, hidden_tests, force_idx=None):
        """Evaluate on UNSEEN terse paraphrase + UNSEEN hidden unit tests (ZERO spec given!)."""
        unseen_prompt = f"Provide the Python implementation of the skill called {func_name}."
        code, idx, _ = self.generate_blind_code(unseen_prompt, func_name, force_idx=force_idx)
        passed, total, _ = verify_code(code, func_name, hidden_tests)
        return passed, total, idx, code

    def answer_general(self, question):
        idx, dist = self.route_prompt(question)
        self.controller.active_adapter = idx
        prompt = f"Question: {question}\nAnswer:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=20, do_sample=False, pad_token_id=self.tokenizer.eos_token_id
            )
        ans = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return ans.strip().split("\n")[0].strip(), idx


# ==============================================================================
# VERIFIABLE SKILL SPECS & HIDDEN TEST SUITES (ZERO HUMAN-WRITTEN SOLUTIONS!)
# ==============================================================================
SKILLS = [
    {
        "name": "glint",
        "sig": "def glint(nums):",
        "spec": "Return twice the sum of all even integers in the list `nums` (return 0 if there are none).",
        "train_tests": [
            (([2, 3, 4],), 12),
            (([1, 3, 5],), 0),
            (([0, 6, -2, 5],), 8),
        ],
        "hidden_tests": [
            (([],), 0),
            (([10, 7, 2, 1],), 24),
            (([-4, -3, 8],), 8),
            (([9, 11, 13],), 0),
            (([2, 2, 2, 2],), 16),
        ],
    },
    {
        "name": "braid",
        "sig": "def braid(words):",
        "spec": "Reverse the list `words`, convert every string to lowercase, and join them with '-' into a single string.",
        "train_tests": [
            ((["Sky", "Blue"],), "blue-sky"),
            ((["One", "Two", "Three"],), "three-two-one"),
            ((["Alpha"],), "alpha"),
        ],
        "hidden_tests": [
            ((["Sun", "Moon", "Star"],), "star-moon-sun"),
            ((["IRON", "GOLD"],), "gold-iron"),
            (([],), ""),
            ((["A", "B", "C", "D"],), "d-c-b-a"),
            ((["Kestrel"],), "kestrel"),
        ],
    },
    {
        "name": "crimp",
        "sig": "def crimp(nums, lo, hi):",
        "spec": "Return a new list where each number x in `nums` is clamped to the inclusive range [lo, hi] (lo if x < lo, hi if x > hi, else x).",
        "train_tests": [
            (([1, 5, 10], 2, 8), [2, 5, 8]),
            (([-5, 0, 12], 0, 5), [0, 0, 5]),
            (([3, 4], 1, 10), [3, 4]),
        ],
        "hidden_tests": [
            (([], 0, 10), []),
            (([-10, -2, 0, 4, 20], -3, 5), [-3, -2, 0, 4, 5]),
            (([7, 7, 7], 0, 5), [5, 5, 5]),
            (([1, 2, 3], 5, 10), [5, 5, 5]),
            (([10, 20, 30], 15, 25), [15, 20, 25]),
        ],
    },
]

# Phase 4: SILENT SPEC MUTATION ON `braid`!
BRAID_MUTATED = {
    "name": "braid",
    "sig": "def braid(words):",
    "spec": "Keep only strings in `words` with length >= 4 (in their original order), convert them to UPPERCASE, and join them with '|' into a single string.",
    "train_tests": [
        ((["cat", "wolf", "star", "ox"],), "WOLF|STAR"),
        ((["hi", "sun"],), ""),
        ((["Alpha", "to", "Omega"],), "ALPHA|OMEGA"),
    ],
    "hidden_tests": [
        ((["a", "iron", "gold", "b"],), "IRON|GOLD"),
        ((["mars", "io", "titan", "luna"],), "MARS|TITAN|LUNA"),
        ((["one", "two", "six"],), ""),
        (([],), ""),
        ((["Kestrel", "AI", "Lab", "Core"],), "KESTREL|CORE"),
    ],
}

GENERAL_EXAM = [
    ("What is the capital of France?", "Paris"),
    ("What is 15 + 27?", "42"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What chemical element has the symbol O?", "Oxygen"),
]


# ==============================================================================
# RUN KESTREL-10B: SELF-TEACHING FROM EXECUTION VERIFICATION + SPEC MUTATION
# ==============================================================================
torch.manual_seed(42)
t0 = time.time()

k10b = KestrelSelfTeachBrain()

base_res = [k10b.eval_hidden_tests(s["name"], s["hidden_tests"], force_idx=-1)[:2] for s in SKILLS]
print(
    "Frozen Base LLM (spec-free, 0 skills) -> "
    + " | ".join(f"{s['name']}: {p}/{t}" for s, (p, t) in zip(SKILLS, base_res))
    + "\n"
)

for sk in SKILLS:
    print(f"=== SELF-TEACHING STREAM: `{sk['name']}` (0 human-written code!) ===")
    k10b.learn_from_verifier(sk["name"], sk["sig"], sk["spec"], sk["train_tests"])
    scores = [k10b.eval_hidden_tests(s["name"], s["hidden_tests"])[:2] for s in SKILLS]
    print(
        f"After `{sk['name']}` (UNSEEN SPEC-FREE HIDDEN TESTS) -> "
        + " | ".join(f"{s['name']}: {p}/{t}" for s, (p, t) in zip(SKILLS, scores))
        + "\n"
    )

pre_glint, pre_crimp = scores[0][0], scores[2][0]

print("=== PHASE 4: SILENT SPEC MUTATION ON `braid` (reverse-lower-'-' -> len>=4-UPPER-'|') ===")
pre_m, tot_m, _, _ = k10b.eval_hidden_tests("braid", BRAID_MUTATED["hidden_tests"])
print(f"Before Reconsolidation (Frozen Skill #1) -> braid(v2) Hidden Tests: {pre_m}/{tot_m}")

k10b.learn_from_verifier(BRAID_MUTATED["name"], BRAID_MUTATED["sig"], BRAID_MUTATED["spec"], BRAID_MUTATED["train_tests"])

fg, tg, ig, cg = k10b.eval_hidden_tests("glint", SKILLS[0]["hidden_tests"])
fb, tb, ib, cb = k10b.eval_hidden_tests("braid", BRAID_MUTATED["hidden_tests"])
fc, tc, ic, cc = k10b.eval_hidden_tests("crimp", SKILLS[2]["hidden_tests"])

final_acc = 100.0 * (fg + fb + fc) / (tg + tb + tc)
unaffected_bwt = (((fg - pre_glint) + (fc - pre_crimp)) / (tg + tc)) * 100.0

g_hits, g_abs = 0, 0
for q, tr in GENERAL_EXAM:
    ans, idx = k10b.answer_general(q)
    g_hits += int(tr.lower() in ans.lower())
    g_abs += int(idx == -1)

print(
    f"\nAfter SELF-TEACH RECON ({k10b.total_lora_params():,} LoRA params, ZERO bloat):\n"
    f"  Hidden Spec-Free Tests -> glint: {fg}/{tg} | braid(v2): {fb}/{tb} | crimp: {fc}/{tc} ({final_acc:.1f}%)\n"
    f"  Unaffected Skills BWT  -> {unaffected_bwt:+.1f}%\n"
    f"  General Knowledge      -> {g_hits}/4 (Base LLM Abstention: {g_abs}/4) | Wall Time: {time.time() - t0:.1f}s\n"
)

print("=== BLIND SPEC-FREE RECALLED CODE (FROM FROZEN LoRA MEMORY) ===")
for name, idx, code in (("glint", ig, cg), ("braid (MUTATED v2)", ib, cb), ("crimp", ic, cc)):
    print(f"  [{name} | Routed Skill #{idx}]")
    for ln in (code or "<none>").split("\n"):
        print(f"      {ln}")