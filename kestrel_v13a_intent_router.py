import gc
import os
import re
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
BRAIN_PATH = "kestrel_v13a_intent.pt"

LORA_RANK = 8
LORA_ALPHA = 16.0
TRAIN_EPOCHS = 50
LR = 1.4e-3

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
    "who", "which", "is", "are", "to", "from", "with", "that", "this", "and", "or",
    "all", "every", "each", "into", "their", "them", "return", "given", "list",
}

# Disjoint generic calibration queries (zero overlap with GENERAL_EXAM!)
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


def content_words(text):
    words = re.findall(r"[a-zA-Z]+", text.lower())
    filtered = [w for w in words if len(w) > 1 and w not in STOPWORDS]
    return filtered if filtered else words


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


def verify_code(code_str, func_name, test_cases):
    if not code_str:
        return 0, len(test_cases), f"No valid `def {func_name}(...):` block found."
    ns = {"__builtins__": SAFE_BUILTINS}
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
                first_err = f"{func_name}{args} -> {got!r}, expected {expected!r}"
        except Exception as exc:
            if first_err is None:
                first_err = f"{func_name}{args} raised {type(exc).__name__}: {exc}"
    return passed, len(test_cases), first_err


# 1. PURE-PYTORCH GROWABLE SKILL LoRA
class _LoRAController:
    def __init__(self):
        self.active_adapter = -1


class IntentLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, controller: _LoRAController, rank=LORA_RANK, alpha=LORA_ALPHA):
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


# 2. KESTREL-13A: DEEP CONTEXTUAL SEMANTIC INTENT ROUTER + CONTINUAL SKILL BRAIN
class KestrelSemanticBrain:
    def __init__(self, model_id=MODEL_ID):
        print(f"Loading foundation model: {model_id} on {DEVICE} ({DTYPE})...")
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

        # ASCII embedding mean for Kestrel-12 Surface-Word baseline comparison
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
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(module, attr) and isinstance(getattr(module, attr), nn.Linear):
                    wrapped = IntentLoRALinear(getattr(module, attr), self.controller)
                    setattr(module, attr, wrapped)
                    self.lora_layers.append(wrapped)

        # Calibrate Deep Contextual Background Manifold (eliminates causal-LM prefix anisotropy!)
        raw_bg = torch.stack([self._raw_intent_vector(q) for q in BG_CALIBRATION_PROMPTS], dim=0)
        self.bg_mean = raw_bg.mean(dim=0)
        self.bg_bank = F.normalize(raw_bg - self.bg_mean, dim=1)  # [12, 2*D]

        self.skills = []  # {"name", "spec", "surface_proto", "intent_bank", "tau"}
        self.per_expert_params = sum(LORA_RANK * (l.in_features + l.out_features) for l in self.lora_layers)
        print(
            f"Kestrel-13A Semantic Intent Engine Ready | Rank-{LORA_RANK} Skill Cost: +{self.per_expert_params:,} params\n"
            f"  Calibrated Deep Hidden-State Intent Space (dim={self.bg_mean.shape[0]}, {len(BG_CALIBRATION_PROMPTS)} neg anchors)\n"
        )

    def total_lora_params(self):
        return len(self.skills) * self.per_expert_params

    # --- KESTREL-12 LEGACY SURFACE-WORD EMBEDDING (FOR DIRECT ABLATION!) ---
    def embed_surface_word(self, word):
        ids = self.tokenizer(word.lower(), return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEVICE)
        with torch.no_grad():
            e = self.model.get_input_embeddings()(ids).float().squeeze(0) - self.emb_mean
            return F.normalize(torch.cat([e[0], e[-1], e.mean(dim=0)], dim=0), dim=0)

    def route_surface_legacy(self, text):
        if not self.skills:
            return -1, 1.0
        words = content_words(text)
        if not words:
            return -1, 1.0
        q_embs = torch.stack([self.embed_surface_word(w) for w in words], dim=0)
        best_idx, best_dist = -1, float("inf")
        for i, sk in enumerate(self.skills):
            d = 1.0 - float(torch.matmul(q_embs, sk["surface_proto"].T).max().item())
            if d < best_dist:
                best_dist = d
                best_idx = i
        return (-1, best_dist) if best_dist > 0.25 else (best_idx, best_dist)

    # --- KESTREL-13A DEEP CONTEXTUAL SEMANTIC INTENT ENCODER ---
    def _raw_intent_vector(self, text):
        """Extract [content_mean_pool(layer -6), final_summary_tok(layer -4)] from frozen 1.5B backbone."""
        self.controller.active_adapter = -1
        pref = "Analyze the exact task or question below:\n"
        suff = "\nCore operation:"
        p_ids = self.tokenizer(pref, add_special_tokens=False)["input_ids"]
        pt_ids = self.tokenizer(pref + text.strip(), add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(pref + text.strip() + suff, return_tensors="pt")["input_ids"].to(DEVICE)

        with torch.no_grad():
            out = self.model(input_ids=full_ids, output_hidden_states=True)
            h_mid = out.hidden_states[-6][0].float()   # [T, D]
            h_late = out.hidden_states[-4][0].float()  # [T, D]

        start, end = len(p_ids), min(len(pt_ids), h_mid.shape[0])
        mean_vec = h_mid[start:end].mean(dim=0) if end > start else h_mid.mean(dim=0)
        last_vec = h_late[-1]
        return torch.cat([mean_vec, last_vec], dim=0)

    def embed_intent(self, text):
        v = self._raw_intent_vector(text) - self.bg_mean
        return F.normalize(v, dim=0)

    def _top_k_sim(self, q_emb, bank, k=3):
        sims = torch.matmul(bank, q_emb)
        kk = min(k, sims.shape[0])
        return float(torch.topk(sims, kk).values.mean().item())

    def dream_intent_paraphrases(self, func_name, spec):
        """Sleep Intent Dreaming: generate 8 keyword-free paraphrases describing the skill's meaning."""
        self.controller.active_adapter = -1
        clean_spec = re.sub(rf"\b{re.escape(func_name)}\b", "the function", spec, flags=re.IGNORECASE)
        msg = (
            f"Write 8 diverse, short one-sentence ways a user might ask a programmer to perform this exact task:\n"
            f"Task: {clean_spec}\n"
            f"Rules: Use plain English synonyms. NEVER mention the word '{func_name}'. Output ONLY 8 lines."
        )
        chat = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": "Output 8 concise paraphrased task requests, one per line."},
             {"role": "user", "content": msg}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = self.tokenizer(chat, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=220, do_sample=True, temperature=0.7, top_p=0.92,
                eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
            )
        raw = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        dreams = [clean_spec]
        for ln in raw.split("\n"):
            s = re.sub(r"^\s*[\d\-\*\•]+[\.\)\:]?\s*", "", ln).strip().strip('"').strip("'")
            if len(s.split()) >= 4 and func_name.lower() not in s.lower():
                dreams.append(s)
        return dreams[:9]

    def build_intent_bank(self, func_name, spec):
        dreams = self.dream_intent_paraphrases(func_name, spec)
        bank = torch.stack([self.embed_intent(d) for d in dreams], dim=0)
        # Auto-calibrate abstention threshold against background negative bank!
        neg_scores = [self._top_k_sim(b, bank, k=3) for b in self.bg_bank]
        neg_max = max(neg_scores)
        tau = max(neg_max + 0.06, 0.24)
        print(f"  [INTENT DREAMING] Indexed {len(dreams)} keyword-free intent vectors (neg_max={neg_max:.2f} -> auto_tau={tau:.2f})")
        return bank, tau

    def route_semantic_intent(self, query):
        """Pure meaning-based routing (ZERO keyword matching!) + calibrated Base LLM abstention."""
        if not self.skills:
            return -1, 0.0, 0.0, 0.0
        q_emb = self.embed_intent(query)
        bg_score = self._top_k_sim(q_emb, self.bg_bank, k=2)

        best_idx, best_score, best_tau = -1, -2.0, 0.0
        for i, sk in enumerate(self.skills):
            sc = self._top_k_sim(q_emb, sk["intent_bank"], k=3)
            if sc > best_score:
                best_score = sc
                best_idx = i
                best_tau = sk["tau"]

        if best_score < best_tau or best_score < bg_score + 0.04:
            return -1, best_score, bg_score, best_tau
        return best_idx, best_score, bg_score, best_tau

    # --- SELF-PLAY + SLEEP DISTILLATION ---
    def wake_self_discover(self, func_name, signature, spec, train_tests, max_attempts=20):
        self.controller.active_adapter = -1
        last_err = None
        for attempt in range(1, max_attempts + 1):
            msg = (
                f"Write a short, clean Python function with exact signature `{signature}`.\n"
                f"Specification: {spec}\nOutput ONLY the Python function. No explanation."
            )
            if last_err and attempt % 2 == 0:
                msg += f"\nPrevious attempt failed: {last_err}\nFix and output ONLY the function."
            chat = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": "You write concise, bug-free Python functions. Output code only."},
                 {"role": "user", "content": msg}],
                tokenize=False, add_generation_prompt=True,
            )
            inputs = self.tokenizer(chat, return_tensors="pt").to(DEVICE)
            do_sample = attempt > 1
            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs, max_new_tokens=150, do_sample=do_sample,
                    temperature=(min(0.9, 0.4 + 0.05 * attempt) if do_sample else None),
                    top_p=(0.92 if do_sample else None),
                    eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
                )
            raw = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            code = extract_python_func(raw, func_name)
            p, t, err = verify_code(code, func_name, train_tests)
            if p == t:
                print(f"  [WAKE SELF-PLAY] Verified `{func_name}` on attempt {attempt}/{max_attempts}!")
                return code
            last_err = err
        raise RuntimeError(f"Self-play failed on `{func_name}`: {last_err}")

    def generate_code_with_adapter(self, idx, func_name):
        self.controller.active_adapter = idx
        prompt = f"Task: Write the Python function {func_name}.\nCode:\n"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=150, do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
            )
        raw = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return extract_python_func(raw, func_name)

    def _sleep_distill(self, idx, func_name, code, train_tests):
        self.controller.active_adapter = idx
        params = [p for l in self.lora_layers for p in l.expert_params(idx)]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)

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
        b_ids = torch.full((len(raw), max_len), pad_id, dtype=torch.long, device=DEVICE)
        b_mask = torch.zeros((len(raw), max_len), dtype=torch.long, device=DEVICE)
        b_lbl = torch.full((len(raw), max_len), -100, dtype=torch.long, device=DEVICE)
        for i, (f_ids, p_len) in enumerate(raw):
            L = f_ids.shape[0]
            b_ids[i, :L] = f_ids.to(DEVICE)
            b_mask[i, :L] = 1
            b_lbl[i, p_len:L] = f_ids[p_len:L].to(DEVICE)

        final_loss = 0.0
        for ep in range(TRAIN_EPOCHS):
            self.controller.active_adapter = idx
            opt.zero_grad()
            loss = self.model(input_ids=b_ids, attention_mask=b_mask, labels=b_lbl).loss
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            final_loss = float(loss.item())
            if final_loss < 0.008 and (ep + 1) >= 8:
                recalled = self.generate_code_with_adapter(idx, func_name)
                if verify_code(recalled, func_name, train_tests)[0] == len(train_tests):
                    break

        for l in self.lora_layers:
            l.freeze_expert(idx)
        print(f"  [SLEEP DISTILL] Verified & froze `{func_name}` in Skill #{idx} ({ep + 1} eps, loss={final_loss:.3f})")

    def learn_or_recon_skill(self, func_name, signature, spec, train_tests):
        existing = [i for i, s in enumerate(self.skills) if s["name"] == func_name]
        code = self.wake_self_discover(func_name, signature, spec, train_tests)
        intent_bank, tau = self.build_intent_bank(func_name, spec)

        if not existing:
            for l in self.lora_layers:
                l.add_expert()
            idx = len(self.skills)
            self.skills.append({
                "name": func_name, "spec": spec,
                "surface_proto": self.embed_surface_word(func_name).unsqueeze(0),
                "intent_bank": intent_bank, "tau": tau,
            })
            print(f"  >>> [NEUROGENESIS] Spawned Skill #{idx} (`{func_name}`) | LoRA Params: {self.total_lora_params():,}")
        else:
            idx = existing[0]
            for l in self.lora_layers:
                l.reset_expert(idx)
            self.skills[idx]["spec"] = spec
            self.skills[idx]["intent_bank"] = intent_bank
            self.skills[idx]["tau"] = tau
            print(f"  >>> [DUAL RECONSOLIDATION] Rewired BOTH weights & semantic intent space of Skill #{idx} (`{func_name}`) in-place!")

        self._sleep_distill(idx, func_name, code, train_tests)

    def answer_general(self, question):
        idx, sc, bg, tau = self.route_semantic_intent(question)
        self.controller.active_adapter = idx
        prompt = f"Question: {question}\nAnswer:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=48, do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
            )
        ans = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return ans.strip().split("\n")[0].strip(), idx, sc, bg, tau

    def save_brain(self, path=BRAIN_PATH):
        payload = {
            "bg_mean": self.bg_mean.detach().cpu(),
            "bg_bank": self.bg_bank.detach().cpu(),
            "skills": [
                {
                    "name": s["name"], "spec": s["spec"],
                    "surface_proto": s["surface_proto"].detach().cpu(),
                    "intent_bank": s["intent_bank"].detach().cpu(), "tau": s["tau"],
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
        print(f"Saved Semantic Intent Brain -> {path} ({mb:.2f} MB | {len(self.skills)} skills)")
        return mb

    def wipe_memory(self):
        for l in self.lora_layers:
            l.clear_experts()
        self.skills = []
        self.controller.active_adapter = -1

    def load_brain(self, path=BRAIN_PATH):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.wipe_memory()
        self.bg_mean = payload["bg_mean"].to(DEVICE)
        self.bg_bank = payload["bg_bank"].to(DEVICE)
        n = len(payload["skills"])
        for l, st in zip(self.lora_layers, payload["lora_state"]):
            for i in range(n):
                l.add_expert()
                with torch.no_grad():
                    l.lora_A[i].copy_(st["A"][i].to(DEVICE))
                    l.lora_B[i].copy_(st["B"][i].to(DEVICE))
                l.freeze_expert(i)
        for s in payload["skills"]:
            self.skills.append({
                "name": s["name"], "spec": s["spec"],
                "surface_proto": s["surface_proto"].to(DEVICE),
                "intent_bank": s["intent_bank"].to(DEVICE), "tau": s["tau"],
            })
        print(f"Cold-loaded Semantic Intent Brain ({n} skills, {self.total_lora_params():,} params)!")


# ==============================================================================
# 4 SKILLS + 12 COMPLETELY KEYWORD-FREE INTENT PARAPHRASES (ZERO SKILL NAMES!)
# ==============================================================================
SKILLS = [
    {
        "name": "glint", "sig": "def glint(nums):",
        "spec": "Return twice the sum of all even integers in the list `nums` (0 if none).",
        "train": [(([2, 3, 4],), 12), (([1, 3, 5],), 0), (([0, 6, -2, 5],), 8)],
        "hidden": [(([],), 0), (([10, 7, 2, 1],), 24), (([-4, -3, 8],), 8), (([9, 11],), 0), (([2, 2, 2],), 12)],
        "intent_queries": [
            "Add up all numbers divisible by two in an array and double the total.",
            "Take a collection of integers, keep only the even values, sum them, and multiply by 2.",
            "Compute double the sum of every even integer in a numeric list.",
        ],
    },
    {
        "name": "crimp", "sig": "def crimp(nums, lo, hi):",
        "spec": "Return a new list where each number x in `nums` is clamped to the inclusive range [lo, hi].",
        "train": [(([1, 5, 10], 2, 8), [2, 5, 8]), (([-5, 0, 12], 0, 5), [0, 0, 5]), (([3, 4], 1, 10), [3, 4])],
        "hidden": [(([], 0, 10), []), (([-10, -2, 0, 4, 20], -3, 5), [-3, -2, 0, 4, 5]), (([7, 7], 0, 5), [5, 5]), (([1, 2], 5, 10), [5, 5]), (([10, 20], 15, 25), [15, 20])],
        "intent_queries": [
            "Restrict every value in an array so nothing drops below a minimum bound or exceeds a maximum bound.",
            "Cap all numbers in a list inside a given lower and upper limit.",
            "Force each element of a numeric sequence to stay within an inclusive low-to-high interval.",
        ],
    },
    {
        "name": "braid", "sig": "def braid(words):",
        "spec": "Reverse the list `words`, convert every string to lowercase, and join them with '-' into a single string.",
        "train": [((["Sky", "Blue"],), "blue-sky"), ((["One", "Two", "Three"],), "three-two-one"), ((["Alpha"],), "alpha")],
        "hidden": [((["Sun", "Moon", "Star"],), "star-moon-sun"), ((["IRON", "GOLD"],), "gold-iron"), (([],), ""), ((["A", "B", "C"],), "c-b-a"), ((["Kestrel"],), "kestrel")],
        "intent_queries": [
            "Flip a list of strings backwards, make them all lowercase, and connect them using hyphens.",
            "Reverse the order of words in a list, convert to small letters, and join with dashes.",
            "Take a sequence of strings, invert their order, lowercase every item, and separate with a minus sign.",
        ],
    },
    {
        "name": "flare", "sig": "def flare(text):",
        "spec": "Count and return how many vowels (a, e, i, o, u, case-insensitive) appear in the string `text`.",
        "train": [(("Hello",), 2), (("AEIOU",), 5), (("rhythm",), 0)],
        "hidden": [(("",), 0), (("Kestrel AI",), 4), (("PYTHON",), 1), (("aEiOu",), 5), (("xyz",), 0)],
        "intent_queries": [
            "Tally the total number of English vowels inside a given piece of text regardless of case.",
            "Count how many occurrences of a, e, i, o, or u appear in a string.",
            "Return the frequency of vowel letters present in an input sentence.",
        ],
    },
]

BRAID_V2 = {
    "name": "braid", "sig": "def braid(words):",
    "spec": "Keep only strings in `words` with length >= 4 (in original order), convert them to UPPERCASE, and join them with '|' into a single string.",
    "train": [((["cat", "wolf", "star", "ox"],), "WOLF|STAR"), ((["hi", "sun"],), ""), ((["Alpha", "to", "Omega"],), "ALPHA|OMEGA")],
    "hidden": [((["a", "iron", "gold", "b"],), "IRON|GOLD"), ((["mars", "io", "titan"],), "MARS|TITAN"), ((["one", "two"],), ""), (([],), ""), ((["Kestrel", "AI", "Core"],), "KESTREL|CORE")],
    "intent_queries": [
        "Filter out words shorter than four letters, capitalize every remaining word in all-caps, and separate them with vertical bars.",
        "Drop strings with fewer than 4 characters, shout the surviving words in uppercase, and glue them using pipe symbols.",
        "Keep only strings of length four or more, convert them to capital letters, and join with '|'.",
    ],
}

GENERAL_EXAM = [
    ("What is the capital of France?", "Paris"),
    ("What is 15 + 27?", "42"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What chemical element has the symbol O?", "Oxygen"),
]


# ==============================================================================
# RUN KESTREL-13A: KEYWORD-FREE SEMANTIC ROUTING ABLATION + DUAL RECONSOLIDATION
# ==============================================================================
torch.manual_seed(42)
t0 = time.time()

k13a = KestrelSemanticBrain()

print("=== PHASE 1: SELF-TEACH 4 SKILLS + DREAM KEYWORD-FREE INTENT MANIFOLDS ===")
for sk in SKILLS:
    k13a.learn_or_recon_skill(sk["name"], sk["sig"], sk["spec"], sk["train"])
    print()

def eval_intent_suite(skill_specs, verbose=False):
    legacy_hits, sem_route_hits, sem_exec_hits, total = 0, 0, 0, 0
    for expected_idx, sk in enumerate(skill_specs):
        for q in sk["intent_queries"]:
            total += 1
            l_idx, _ = k13a.route_surface_legacy(q)
            legacy_hits += int(l_idx == expected_idx)

            s_idx, sc, bg, tau = k13a.route_semantic_intent(q)
            routed_ok = (s_idx == expected_idx)
            sem_route_hits += int(routed_ok)

            exec_ok = False
            if routed_ok:
                code = k13a.generate_code_with_adapter(s_idx, sk["name"])
                p, t, _ = verify_code(code, sk["name"], sk["hidden"])
                exec_ok = (p == t)
            sem_exec_hits += int(exec_ok)

            if verbose:
                got_name = k13a.skills[s_idx]["name"] if s_idx >= 0 else "ABSTAIN(#-1)"
                print(
                    f"  [Target:{sk['name']:<5} -> Got:{got_name:<12} | sc={sc:.2f} bg={bg:.2f} tau={tau:.2f}] "
                    f"{'PASS' if exec_ok else 'MISS'} | {q[:68]}"
                )
    return legacy_hits, sem_route_hits, sem_exec_hits, total

print("=== PHASE 2: KEYWORD-FREE SEMANTIC INTENT ABLATION (12 QUERIES, ZERO SKILL NAMES!) ===")
leg1, sr1, se1, tot1 = eval_intent_suite(SKILLS, verbose=True)
print(
    f"\n--> Kestrel-12 Surface-Word Router (Legacy)      : {leg1}/{tot1} ({100.0 * leg1 / tot1:.1f}%)\n"
    f"--> Kestrel-13A Deep Semantic Intent Router      : {sr1}/{tot1} routed ({100.0 * sr1 / tot1:.1f}%) | "
    f"{se1}/{tot1} end-to-end hidden tests PASS!\n"
)

print("=== PHASE 3: DUAL RECONSOLIDATION ON `braid` (WEIGHTS + SEMANTIC INTENT SHIFT!) ===")
k13a.learn_or_recon_skill(BRAID_V2["name"], BRAID_V2["sig"], BRAID_V2["spec"], BRAID_V2["train"])

SKILLS_V2 = [SKILLS[0], SKILLS[1], BRAID_V2, SKILLS[3]]
leg2, sr2, se2, tot2 = eval_intent_suite(SKILLS_V2, verbose=True)

# Check General Knowledge Non-Interference
g_hits, g_abs = 0, 0
print("\n=== PHASE 4: GENERAL KNOWLEDGE NON-INTERFERENCE (MUST ABSTAIN TO BASE #-1) ===")
for q, tr in GENERAL_EXAM:
    ans, idx, sc, bg, tau = k13a.answer_general(q)
    ok = tr.lower() in ans.lower()
    g_hits += int(ok)
    g_abs += int(idx == -1)
    print(f"  [Routed:{'Base #-1' if idx == -1 else f'Skill #{idx}'} | sc={sc:.2f} bg={bg:.2f} tau={tau:.2f}] Q: {q} -> A: {ans} ({'OK' if ok else 'MISS'})")

# Cold-Boot Reload Proof
print("\n=== PHASE 5: COLD-BOOT SEMANTIC INTENT BRAIN RELOAD ===")
k13a.save_brain(BRAIN_PATH)
k13a.wipe_memory()
k13a.load_brain(BRAIN_PATH)
_, sr3, se3, tot3 = eval_intent_suite(SKILLS_V2, verbose=False)

print(
    f"\nFINAL KESTREL-13A SUMMARY:\n"
    f"  Keyword-Free Routing : {sr2}/{tot2} ({100.0 * sr2 / tot2:.1f}%) vs Legacy Surface Router {leg2}/{tot2} | End-to-End Exec: {se2}/{tot2}\n"
    f"  Post-Reload Verified : {se3}/{tot3} | General Knowledge: {g_hits}/4 (Base Abstention: {g_abs}/4)\n"
    f"  Total LoRA Params    : {k13a.total_lora_params():,} (0 bloat on recon) | Wall Time: {time.time() - t0:.1f}s"
)

del k13a
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print("[VRAM Cleared — Ready for Kestrel-13B!]")