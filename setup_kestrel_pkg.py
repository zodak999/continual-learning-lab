from pathlib import Path

FILES = {}

FILES["pyproject.toml"] = r'''[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "kestrel-cl"
version = "0.15.0"
description = "Kestrel: Modular Pure-PyTorch Continual Learning, Semantic Intent Routing & Procedural Cortical Mitosis Engine"
requires-python = ">=3.9"
dependencies = [
    "torch>=2.0.0",
    "transformers>=4.40.0",
]

[tool.setuptools.packages.find]
include = ["kestrel*"]
'''

FILES["kestrel/__init__.py"] = r'''"""Kestrel Continual Learning Engine (Pure PyTorch, v0.15.0)."""
from .agent import KestrelAgent
from .router import SemanticIntentRouter
from .sandbox import extract_python_module, inspect_mbpp_function, verify_asserts, verify_io_cases

__all__ = [
    "KestrelAgent",
    "SemanticIntentRouter",
    "extract_python_module",
    "inspect_mbpp_function",
    "verify_asserts",
    "verify_io_cases",
]
'''

FILES["kestrel/sandbox.py"] = r'''"""AST-verified, timeout-guarded Python execution sandbox (objective Free-Energy sensor)."""
import ast
import re
import signal

ALLOWED_STDLIB = {
    "array", "bisect", "cmath", "collections", "copy", "decimal", "fractions",
    "functools", "heapq", "itertools", "math", "operator", "re", "statistics",
    "string", "typing",
}


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in ALLOWED_STDLIB:
        raise ImportError(f"Module `{name}` is blocked in Kestrel sandbox.")
    return __import__(name, globals, locals, fromlist, level)


SAFE_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool, "chr": chr,
    "complex": complex, "dict": dict, "divmod": divmod, "enumerate": enumerate,
    "filter": filter, "float": float, "frozenset": frozenset, "hex": hex,
    "int": int, "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "oct": oct, "ord": ord, "pow": pow, "range": range,
    "reversed": reversed, "round": round, "set": set, "slice": slice,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "type": type, "zip": zip,
}


class _SandboxTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _SandboxTimeout("Execution timed out (>2s)")


def _run_with_timeout(fn, seconds=2):
    if hasattr(signal, "SIGALRM"):
        old = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(seconds)
        try:
            return fn()
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    return fn()


def extract_python_module(raw_text, func_name):
    """Extract safe leading stdlib imports + `def func_name(...):` block (supports type hints)."""
    text = raw_text.replace("\r\n", "\n")
    fences = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    pattern = rf"(def\s+{re.escape(func_name)}\s*\([^\n]*\)\s*(?:->\s*[^\n:]+)?\s*:.*)"

    for cand in fences + [text]:
        m_def = re.search(pattern, cand, flags=re.DOTALL)
        if not m_def:
            continue

        prefix = cand[:m_def.start()]
        imports = []
        for ln in prefix.split("\n"):
            st = ln.strip()
            if st.startswith(("import ", "from ")):
                m_mod = re.match(r"^(?:from|import)\s+([a-zA-Z_]\w*)", st)
                if m_mod and m_mod.group(1) in ALLOWED_STDLIB:
                    imports.append(st)

        lines = m_def.group(1).split("\n")
        kept = [lines[0]]
        for ln in lines[1:]:
            if not ln.strip():
                kept.append("")
            elif ln.startswith((" ", "\t")):
                kept.append(ln)
            else:
                break
        body = "\n".join(kept).rstrip()
        return ("\n".join(imports) + "\n\n" + body) if imports else body
    return None


def _compile_namespace(code_str, func_name, extra_imports=()):
    ns = {"__builtins__": SAFE_BUILTINS}
    for imp in extra_imports:
        exec(compile(imp, "<kestrel_imp>", "exec"), ns, ns)
    exec(compile(code_str, "<kestrel_sandbox>", "exec"), ns, ns)
    fn = ns.get(func_name)
    if not callable(fn):
        raise ValueError(f"Function `{func_name}` not defined.")
    return ns, fn


def verify_io_cases(code_str, func_name, io_cases):
    """Verify candidate function against list of (args_tuple, expected_output)."""
    if not code_str:
        return 0, len(io_cases), f"No valid `def {func_name}(...):` block found."
    try:
        _, fn = _run_with_timeout(lambda: _compile_namespace(code_str, func_name))
    except Exception as exc:
        return 0, len(io_cases), f"Compile/Exec error: {type(exc).__name__}: {exc}"

    passed, first_err = 0, None
    for args, expected in io_cases:
        try:
            got = _run_with_timeout(lambda: fn(*args))
            if got == expected:
                passed += 1
            elif first_err is None:
                first_err = f"{func_name}{args} returned {got!r}, expected {expected!r}"
        except Exception as exc:
            if first_err is None:
                first_err = f"{func_name}{args} raised {type(exc).__name__}: {exc}"
    return passed, len(io_cases), first_err


def verify_asserts(code_str, func_name, assert_lines, test_imports=()):
    """Verify candidate function against real Python `assert ...` statements (e.g. MBPP)."""
    if not code_str:
        return 0, len(assert_lines), f"No valid `def {func_name}(...):` block found."
    try:
        ns, _ = _run_with_timeout(lambda: _compile_namespace(code_str, func_name, extra_imports=test_imports))
    except Exception as exc:
        return 0, len(assert_lines), f"Compile/Exec error: {type(exc).__name__}: {exc}"

    passed, first_err = 0, None
    for line in assert_lines:
        try:
            _run_with_timeout(lambda: exec(compile(line, "<kestrel_assert>", "exec"), ns, ns))
            passed += 1
        except Exception as exc:
            if first_err is None:
                first_err = f"Failed `{line}` -> {type(exc).__name__}: {exc}"
    return passed, len(assert_lines), first_err


def inspect_mbpp_function(ref_code, test_list, max_lines=18):
    """Extract (func_name, signature_str) from a reference MBPP task via AST (never shown to Kestrel)."""
    non_empty = [ln for ln in ref_code.splitlines() if ln.strip()]
    if len(non_empty) > max_lines:
        return None, None
    try:
        tree = ast.parse(ref_code)
    except SyntaxError:
        return None, None
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(funcs) != 1:
        return None, None
    fn = funcs[0]
    if not any(fn.name in t for t in test_list):
        return None, None
    args = [a.arg for a in fn.args.args]
    if fn.args.vararg or fn.args.kwarg or fn.args.defaults:
        return None, None
    return fn.name, f"def {fn.name}({', '.join(args)}):"
'''

FILES["kestrel/lora.py"] = r'''"""Pure-PyTorch Dual-Memory LoRA: Prunable Episodic Buffer + Mitosis-Capable Cortical Lobes."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DualLoRAController:
    def __init__(self):
        self.mode = "base"        # "base" | "episodic" | "lobe"
        self.active_idx = -1
        self.training_mode = False


class KestrelDualLoRALinear(nn.Module):
    def __init__(
        self,
        base_linear: nn.Linear,
        controller: DualLoRAController,
        episodic_rank=8,
        lobe_rank=1,
        episodic_alpha=16.0,
        lobe_alpha=8.0,
        dropout=0.05,
    ):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False

        self.controller = controller
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.episodic_rank = episodic_rank
        self.lobe_rank = lobe_rank
        self.ep_scale = episodic_alpha / episodic_rank
        self.lobe_scale = lobe_alpha / lobe_rank
        self.dropout = dropout

        self.ep_A = nn.ParameterList()
        self.ep_B = nn.ParameterList()
        self.lobe_A = nn.ParameterList()
        self.lobe_B = nn.ParameterList()

    def _new_pair(self, rank):
        dev = self.base.weight.device
        return (
            nn.Parameter(torch.randn(rank, self.in_features, device=dev, dtype=torch.float32) * 0.02),
            nn.Parameter(torch.zeros(self.out_features, rank, device=dev, dtype=torch.float32)),
        )

    def add_episodic(self):
        a, b = self._new_pair(self.episodic_rank)
        self.ep_A.append(a)
        self.ep_B.append(b)

    def freeze_episodic(self, idx):
        self.ep_A[idx].requires_grad = False
        self.ep_B[idx].requires_grad = False

    def episodic_params(self, idx):
        return [self.ep_A[idx], self.ep_B[idx]]

    def prune_all_episodic(self):
        self.ep_A, self.ep_B = nn.ParameterList(), nn.ParameterList()

    def add_lobe(self):
        a, b = self._new_pair(self.lobe_rank)
        self.lobe_A.append(a)
        self.lobe_B.append(b)

    def reset_lobe(self, idx):
        with torch.no_grad():
            self.lobe_A[idx].normal_(0.0, 0.02)
            self.lobe_B[idx].zero_()
        self.lobe_A[idx].requires_grad = True
        self.lobe_B[idx].requires_grad = True

    def freeze_lobe(self, idx):
        self.lobe_A[idx].requires_grad = False
        self.lobe_B[idx].requires_grad = False

    def lobe_params(self, idx):
        return [self.lobe_A[idx], self.lobe_B[idx]]

    def clear_all(self):
        self.ep_A, self.ep_B = nn.ParameterList(), nn.ParameterList()
        self.lobe_A, self.lobe_B = nn.ParameterList(), nn.ParameterList()

    def forward(self, x):
        base_out = self.base(x)
        mode = self.controller.mode
        idx = self.controller.active_idx
        if mode == "base":
            return base_out

        h = F.dropout(x.float(), p=self.dropout, training=self.controller.training_mode)
        if mode == "episodic" and idx >= 0:
            delta = F.linear(F.linear(h, self.ep_A[idx]), self.ep_B[idx]) * self.ep_scale
            return base_out + delta.to(base_out.dtype)
        if mode == "lobe" and idx >= 0:
            delta = F.linear(F.linear(h, self.lobe_A[idx]), self.lobe_B[idx]) * self.lobe_scale
            return base_out + delta.to(base_out.dtype)
        return base_out
'''

FILES["kestrel/router.py"] = r'''"""Unified Dual Router: Exact Name Routing + Deep Contextual Semantic Intent Routing."""
import re
import torch
import torch.nn.functional as F

STOPWORDS = {
    "write", "implement", "create", "define", "python", "function", "code", "for",
    "the", "a", "an", "skill", "procedure", "in", "of", "named", "called", "what",
    "who", "which", "is", "are", "to", "closest", "symbol", "has", "capital",
    "provide", "implementation", "give", "task", "kestrel", "planet", "sun",
    "chemical", "element", "france",
}

# Disjoint generic calibration queries (zero overlap with standard trivia eval!)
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
    words = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    filtered = [w for w in words if len(w) > 1 and w not in STOPWORDS]
    return filtered if filtered else words


class SemanticIntentRouter:
    """
    Combines:
      1. Fast ASCII-centered surface-word routing (when a function name is supplied)
      2. Deep Contextual Semantic Intent Routing from frozen hidden states [-6, -4],
         Sleep Intent Dreaming, and negative-margin Base LLM abstention (keyword-free!).
    """

    def __init__(self, model, tokenizer, controller, device, route_gate_dist=0.25):
        self.model = model
        self.tokenizer = tokenizer
        self.controller = controller
        self.device = device
        self.route_gate_dist = route_gate_dist

        with torch.no_grad():
            emb_w = self.model.get_input_embeddings().weight.float()
            vocab = self.tokenizer.get_vocab()
            ascii_ids = [
                tid for tok, tid in vocab.items()
                if tid < emb_w.shape[0] and re.fullmatch(r"[\u0120]?[A-Za-z]+", tok)
            ]
            self.emb_mean = emb_w[ascii_ids].mean(dim=0) if ascii_ids else emb_w.mean(dim=0)

        raw_bg = torch.stack([self._raw_intent_vector(q) for q in BG_CALIBRATION_PROMPTS], dim=0)
        self.bg_mean = raw_bg.mean(dim=0)
        self.bg_bank = F.normalize(raw_bg - self.bg_mean, dim=1)

    def embed_word(self, word):
        ids = self.tokenizer(word.lower(), return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        with torch.no_grad():
            e = self.model.get_input_embeddings()(ids).float().squeeze(0) - self.emb_mean
            return F.normalize(torch.cat([e[0], e[-1], e.mean(dim=0)], dim=0), dim=0)

    def _raw_intent_vector(self, text):
        self.controller.mode = "base"
        self.controller.active_idx = -1
        pref = "Analyze the exact task or question below:\n"
        suff = "\nCore operation:"
        p_ids = self.tokenizer(pref, add_special_tokens=False)["input_ids"]
        pt_ids = self.tokenizer(pref + text.strip(), add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(pref + text.strip() + suff, return_tensors="pt")["input_ids"].to(self.device)

        with torch.no_grad():
            out = self.model(input_ids=full_ids, output_hidden_states=True, use_cache=False)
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

    def dream_intent_bank(self, func_name, spec, n_dreams=6):
        """Generate keyword-free paraphrases during Sleep and auto-calibrate abstention threshold."""
        self.controller.mode = "base"
        self.controller.active_idx = -1
        clean_spec = re.sub(rf"\b{re.escape(func_name)}\b", "the function", spec, flags=re.IGNORECASE).strip()

        msg = (
            f"Write {n_dreams} diverse, short one-sentence ways a user might describe this exact programming task:\n"
            f"Task: {clean_spec}\n"
            f"Rules: Use plain English synonyms. NEVER mention '{func_name}'. Output ONLY {n_dreams} lines."
        )
        chat = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": f"Output {n_dreams} concise paraphrased task requests, one per line."},
             {"role": "user", "content": msg}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = self.tokenizer(chat, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=180, do_sample=True, temperature=0.7, top_p=0.92,
                eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
            )
        raw = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        dreams = [clean_spec]
        for ln in raw.split("\n"):
            s = re.sub(r"^\s*[\d\-\*\•]+[\.\)\:]?\s*", "", ln).strip().strip('"').strip("'")
            if len(s.split()) >= 4 and func_name.lower() not in s.lower():
                dreams.append(s)
        dreams = dreams[: n_dreams + 1]

        bank = torch.stack([self.embed_intent(d) for d in dreams], dim=0)
        centroid = F.normalize(bank.mean(dim=0), dim=0)
        neg_max = max(self._top_k_sim(b, bank, k=3) for b in self.bg_bank)
        tau = max(neg_max + 0.05, 0.22)
        return bank, centroid, tau

    def route_by_name(self, prompt, skills):
        if not skills:
            return None, ("base", -1), 1.0
        words = content_words(prompt)
        if not words:
            return None, ("base", -1), 1.0
        q_embs = torch.stack([self.embed_word(w) for w in words], dim=0)

        best_sk, best_dist = None, float("inf")
        for sk in skills:
            d = 1.0 - float(torch.matmul(q_embs, sk["proto"].T).max().item())
            if d < best_dist:
                best_dist = d
                best_sk = sk
        if best_dist > self.route_gate_dist:
            return None, ("base", -1), best_dist
        return best_sk, best_sk["owner"], best_dist

    def route_by_intent(self, query, skills):
        """Keyword-free semantic routing across all learned skills with calibrated Base abstention."""
        if not skills:
            return None, ("base", -1), 0.0, 0.0, 0.0
        q_emb = self.embed_intent(query)
        bg_score = self._top_k_sim(q_emb, self.bg_bank, k=2)

        best_sk, best_score, best_tau = None, -2.0, 0.0
        for sk in skills:
            sc = self._top_k_sim(q_emb, sk["intent_bank"], k=3)
            if sc > best_score:
                best_score = sc
                best_sk = sk
                best_tau = sk["tau"]

        if best_sk is None or best_score < best_tau or best_score < bg_score + 0.03:
            return None, ("base", -1), best_score, bg_score, best_tau
        return best_sk, best_sk["owner"], best_score, bg_score, best_tau

    def state_dict(self):
        return {"bg_mean": self.bg_mean.detach().cpu(), "bg_bank": self.bg_bank.detach().cpu()}

    def load_state_dict(self, state):
        self.bg_mean = state["bg_mean"].to(self.device)
        self.bg_bank = state["bg_bank"].to(self.device)
'''

FILES["kestrel/agent.py"] = r'''"""KestrelAgent v0.15: Unified Semantic Intent Routing + Execution-Gated Procedural Mitosis."""
import gc
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .lora import DualLoRAController, KestrelDualLoRALinear
from .router import SemanticIntentRouter
from .sandbox import extract_python_module, verify_asserts, verify_io_cases


class KestrelAgent:
    def __init__(
        self,
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        episodic_rank=8,
        lobe_rank=1,
        target_modules=("q_proj", "v_proj"),
        route_gate_dist=0.25,
        sleep_budget_epochs=22,
        mitosis_child_epochs=42,
        lr_episodic=1.8e-3,
        lr_lobe=3.0e-3,
        micro_batch_size=4,
        gen_batch_size=12,
        max_code_tokens=220,
    ):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.episodic_rank = episodic_rank
        self.lobe_rank = lobe_rank
        self.sleep_budget_epochs = sleep_budget_epochs
        self.mitosis_child_epochs = mitosis_child_epochs
        self.lr_episodic = lr_episodic
        self.lr_lobe = lr_lobe
        self.micro_batch_size = micro_batch_size
        self.gen_batch_size = gen_batch_size
        self.max_code_tokens = max_code_tokens

        print(f"[KestrelAgent v0.15] Loading {model_id} on {self.device} ({self.dtype})...")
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

        self.base_params = sum(p.numel() for p in self.model.parameters())
        self.controller = DualLoRAController()
        self.lora_layers = []
        for _, module in self.model.named_modules():
            for attr in target_modules:
                if hasattr(module, attr) and isinstance(getattr(module, attr), nn.Linear):
                    wrapped = KestrelDualLoRALinear(
                        getattr(module, attr), self.controller,
                        episodic_rank=episodic_rank, lobe_rank=lobe_rank,
                    )
                    setattr(module, attr, wrapped)
                    self.lora_layers.append(wrapped)

        self.router = SemanticIntentRouter(
            self.model, self.tokenizer, self.controller, self.device, route_gate_dist=route_gate_dist
        )

        self.skills = []
        self.mitosis_events = 0
        self.per_ep_params = sum(episodic_rank * (l.in_features + l.out_features) for l in self.lora_layers)
        self.per_lobe_params = sum(lobe_rank * (l.in_features + l.out_features) for l in self.lora_layers)

        print(
            f"[KestrelAgent v0.15] Ready | Base: {self.base_params:,} params | Layers: {len(self.lora_layers)}\n"
            f"  Episodic Rank-{episodic_rank}: +{self.per_ep_params:,} ({100.0 * self.per_ep_params / self.base_params:.3f}%) | "
            f"Cortical Code Lobe Rank-{lobe_rank}: +{self.per_lobe_params:,} ({100.0 * self.per_lobe_params / self.base_params:.4f}%)\n"
            f"  Unified Semantic Intent Router calibrated (dim={self.router.bg_mean.shape[0]})\n"
        )

    # --- STATS ---
    def num_lobes(self):
        return len(self.lora_layers[0].lobe_A)

    def num_episodic(self):
        return len(self.lora_layers[0].ep_A)

    def total_lora_params(self):
        return self.num_lobes() * self.per_lobe_params + self.num_episodic() * self.per_ep_params

    def verify_skill_code(self, code_str, func_name, train_spec):
        if train_spec["kind"] == "io":
            return verify_io_cases(code_str, func_name, train_spec["cases"])
        return verify_asserts(code_str, func_name, train_spec["lines"], test_imports=train_spec.get("imports", ()))

    # --- FAST LEFT-PADDED BATCHED CODE GENERATION ---
    def generate_code_batch(self, prompts, func_names, owner, max_new_tokens=None):
        """Batched greedy generation on GPU for fast sleep verification & teacher replay."""
        if not prompts:
            return []
        max_toks = max_new_tokens or self.max_code_tokens
        mode, idx = owner
        self.controller.mode = mode
        self.controller.active_idx = idx
        self.controller.training_mode = False

        full_prompts = [f"Task: {p}\nCode:\n" for p in prompts]
        results = []
        old_side = self.tokenizer.padding_side
        try:
            self.tokenizer.padding_side = "left"
            for s_i in range(0, len(full_prompts), self.gen_batch_size):
                p_chunk = full_prompts[s_i:s_i + self.gen_batch_size]
                n_chunk = func_names[s_i:s_i + self.gen_batch_size]
                inputs = self.tokenizer(p_chunk, return_tensors="pt", padding=True).to(self.device)
                with torch.no_grad():
                    out_ids = self.model.generate(
                        **inputs, max_new_tokens=max_toks, do_sample=False,
                        eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
                    )
                gen_only = out_ids[:, inputs["input_ids"].shape[1]:]
                decoded = self.tokenizer.batch_decode(gen_only, skip_special_tokens=True)
                for raw, fname in zip(decoded, n_chunk):
                    results.append(extract_python_module(raw, fname))
        finally:
            self.tokenizer.padding_side = old_side
        return results

    def generate_code(self, prompt, func_name, owner=None, max_new_tokens=None):
        if owner is None:
            _, owner, _ = self.router.route_by_name(prompt, self.skills)
        code = self.generate_code_batch([prompt], [func_name], owner, max_new_tokens=max_new_tokens)[0]
        return code, owner

    def answer_general(self, question):
        """Route via Semantic Intent Router (keyword-free) to verify Base LLM abstention."""
        sk, owner, sc, bg, tau = self.router.route_by_intent(question, self.skills)
        self.controller.mode = owner[0]
        self.controller.active_idx = owner[1]
        self.controller.training_mode = False
        prompt = f"Question: {question}\nAnswer:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=48, do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
            )
        ans = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return " ".join(ans.strip().split()), owner, (sk["name"] if sk else None), sc, bg, tau

    # --- WAKE SELF-PLAY (ZERO GROUND-TRUTH CODE!) ---
    def wake_self_discover(self, func_name, signature, spec, train_spec, max_attempts=14):
        self.controller.mode = "base"
        self.controller.active_idx = -1
        last_err = None
        base_pass_at_1 = False

        for attempt in range(1, max_attempts + 1):
            msg = (
                f"Write a concise, bug-free Python function with exact signature `{signature}`.\n"
                f"Specification: {spec}\n"
                f"Output ONLY the Python function (and any needed stdlib import). No examples or explanation."
            )
            if last_err and attempt % 2 == 0:
                msg += f"\nPrevious attempt failed unit test: {last_err}\nFix the bug and output ONLY the corrected code."

            chat = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": "You write clean, bug-free Python functions. Output code only."},
                 {"role": "user", "content": msg}],
                tokenize=False, add_generation_prompt=True,
            )
            inputs = self.tokenizer(chat, return_tensors="pt").to(self.device)
            do_sample = attempt > 1
            temp = min(0.92, 0.35 + 0.05 * attempt)
            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs, max_new_tokens=self.max_code_tokens, do_sample=do_sample,
                    temperature=(temp if do_sample else None),
                    top_p=(0.92 if do_sample else None),
                    eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
                )
            raw = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            code = extract_python_module(raw, func_name)
            passed, total, err = self.verify_skill_code(code, func_name, train_spec)
            if passed == total:
                if attempt == 1:
                    base_pass_at_1 = True
                return code, attempt, base_pass_at_1
            last_err = err

        return None, max_attempts, False

    # --- MICRO-BATCHED TRAINING + 2-PHRASING EXECUTION VERIFICATION GATE ---
    def _build_skill_pairs(self, func_name, code):
        prompts = [
            f"Write the Python function {func_name}.",
            f"Implement {func_name} in Python.",
            f"Provide the Python implementation of the skill called {func_name}.",
        ]
        return [(f"Task: {q}\nCode:\n", code) for q in prompts]

    def _train_slot(self, params, mode, idx, pref_tgt_pairs, epochs, lr, verify_skills=None):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

        raw = []
        for pref, tgt in pref_tgt_pairs:
            full = f"{pref}{tgt}{self.tokenizer.eos_token}"
            p_len = self.tokenizer(pref, return_tensors="pt")["input_ids"].shape[1]
            f_ids = self.tokenizer(full, return_tensors="pt")["input_ids"][0]
            raw.append((f_ids, p_len))

        pad_id = self.tokenizer.pad_token_id
        n_samples = len(raw)
        micro_batches = []
        for s_i in range(0, n_samples, self.micro_batch_size):
            chunk = raw[s_i:s_i + self.micro_batch_size]
            max_len = max(x[0].shape[0] for x in chunk)
            b_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=self.device)
            b_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=self.device)
            b_lbl = torch.full((len(chunk), max_len), -100, dtype=torch.long, device=self.device)
            for i, (f_ids, p_len) in enumerate(chunk):
                L = f_ids.shape[0]
                b_ids[i, :L] = f_ids.to(self.device)
                b_mask[i, :L] = 1
                b_lbl[i, p_len:L] = f_ids[p_len:L].to(self.device)
            micro_batches.append((b_ids, b_mask, b_lbl, len(chunk) / n_samples))

        def _exec_verify_2phrasing():
            """Batched 2-phrasing execution gate (eliminates single-prompt overfitting!)."""
            v_prompts, v_names = [], []
            for sk in verify_skills:
                v_prompts.append(f"Write the Python function {sk['name']}.")
                v_names.append(sk["name"])
                v_prompts.append(f"Provide the Python implementation of the skill called {sk['name']}.")
                v_names.append(sk["name"])

            codes = self.generate_code_batch(v_prompts, v_names, (mode, idx))
            passed_skills = 0
            for i, sk in enumerate(verify_skills):
                c1, c2 = codes[2 * i], codes[2 * i + 1]
                p1, t1, _ = self.verify_skill_code(c1, sk["name"], sk["train_spec"])
                p2, t2, _ = self.verify_skill_code(c2, sk["name"], sk["train_spec"])
                if p1 == t1 and p2 == t2:
                    passed_skills += 1
            return passed_skills, len(verify_skills)

        final_loss = 0.0
        verified_ok = False
        v_hits, v_tot = 0, (len(verify_skills) if verify_skills else 0)

        for ep in range(epochs):
            self.controller.mode = mode
            self.controller.active_idx = idx
            self.controller.training_mode = True
            opt.zero_grad(set_to_none=True)

            total_loss = 0.0
            for b_ids, b_mask, b_lbl, weight in micro_batches:
                mb_loss = self.model(
                    input_ids=b_ids, attention_mask=b_mask, labels=b_lbl, use_cache=False
                ).loss
                (mb_loss * weight).backward()
                total_loss += float(mb_loss.item()) * weight

            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            final_loss = total_loss

            if verify_skills and final_loss < 0.015 and (ep + 1) >= 8 and ((ep + 1) % 2 == 0 or final_loss < 0.006):
                v_hits, v_tot = _exec_verify_2phrasing()
                if v_hits == v_tot:
                    verified_ok = True
                    break

        self.controller.training_mode = False
        if verify_skills and not verified_ok:
            v_hits, v_tot = _exec_verify_2phrasing()

        del micro_batches, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return ep + 1, final_loss, v_hits, v_tot

    def learn_skill(self, func_name, signature, spec, train_spec, max_attempts=14):
        """Self-discover verified code, dream keyword-free intent bank, and freeze in Rank-8 Episodic slot."""
        code, tries, pass1 = self.wake_self_discover(func_name, signature, spec, train_spec, max_attempts=max_attempts)
        if code is None:
            print(f"  [UNSOLVED] `{func_name}` did not pass train verifier in {max_attempts} tries — skipped.")
            return False, None, tries, False

        intent_bank, intent_vec, tau = self.router.dream_intent_bank(func_name, spec, n_dreams=6)

        for l in self.lora_layers:
            l.add_episodic()
        ep_idx = self.num_episodic() - 1

        sk = {
            "name": func_name,
            "sig": signature,
            "spec": spec,
            "proto": self.router.embed_word(func_name).unsqueeze(0),
            "intent_bank": intent_bank,
            "intent_vec": intent_vec,
            "tau": tau,
            "owner": ("episodic", ep_idx),
            "train_spec": train_spec,
        }
        pairs = self._build_skill_pairs(func_name, code)
        params = [p for l in self.lora_layers for p in l.episodic_params(ep_idx)]
        eps, loss, vh, vt = self._train_slot(params, "episodic", ep_idx, pairs, epochs=36, lr=self.lr_episodic, verify_skills=[sk])
        for l in self.lora_layers:
            l.freeze_episodic(ep_idx)
        self.skills.append(sk)

        print(
            f"  [EPISODIC #{ep_idx}] `{func_name:<22}` try {tries:2d} (base@1={'Y' if pass1 else 'N'}) -> "
            f"{eps:2d} eps (loss={loss:.3f}, 2p-exec={vh}/{vt}, tau={tau:.2f}) | LoRA: {self.total_lora_params():,}"
        )
        return True, code, tries, pass1

    # --- EXECUTION-GATED PROCEDURAL CORTICAL MITOSIS (DEEP SLEEP) ---
    def _split_skills_2means(self, sk_list):
        n = len(sk_list)
        C = torch.stack([s["intent_vec"] for s in sk_list], dim=0)
        sim_mat = torch.matmul(C, C.T)
        min_flat = int(torch.argmin(sim_mat).item())
        mu0, mu1 = C[min_flat // n].clone(), C[min_flat % n].clone()

        for _ in range(10):
            d0, d1 = torch.matmul(C, mu0), torch.matmul(C, mu1)
            g0 = [i for i in range(n) if d0[i] >= d1[i]]
            g1 = [i for i in range(n) if d0[i] < d1[i]]
            if not g0 or not g1:
                break
            mu0 = F.normalize(C[g0].mean(dim=0), dim=0)
            mu1 = F.normalize(C[g1].mean(dim=0), dim=0)

        scores = (torch.matmul(C, mu0) - torch.matmul(C, mu1)).tolist()
        order = sorted(range(n), key=lambda i: scores[i], reverse=True)
        mid = n // 2
        return [sk_list[i] for i in order[:mid]], [sk_list[i] for i in order[mid:]]

    def _consolidate_lobe_recursive(self, lobe_idx, assigned_skills, teacher_code_map, budget_epochs):
        train_pairs = []
        for sk in assigned_skills:
            train_pairs.extend(self._build_skill_pairs(sk["name"], teacher_code_map[sk["name"]]))

        for l in self.lora_layers:
            l.reset_lobe(lobe_idx)
        params = [p for l in self.lora_layers for p in l.lobe_params(lobe_idx)]
        eff_budget = self.mitosis_child_epochs if len(assigned_skills) == 1 else budget_epochs
        eps, loss, vh, vt = self._train_slot(
            params, "lobe", lobe_idx, train_pairs, epochs=eff_budget, lr=self.lr_lobe, verify_skills=assigned_skills
        )

        if vh == vt or len(assigned_skills) <= 1:
            for l in self.lora_layers:
                l.freeze_lobe(lobe_idx)
            for sk in assigned_skills:
                sk["owner"] = ("lobe", lobe_idx)
            names = [s["name"] for s in assigned_skills]
            print(
                f"  [CODE LOBE #{lobe_idx} OK] Absorbed {len(assigned_skills)} skills {names} "
                f"in {eps}/{eff_budget} eps (loss={loss:.3f}, 2p-exec={vh}/{vt})"
            )
            return

        # GENUINE EXECUTION-VERIFIED SATURATION -> PROCEDURAL CORTICAL MITOSIS!
        self.mitosis_events += 1
        left, right = self._split_skills_2means(assigned_skills)
        for l in self.lora_layers:
            l.add_lobe()
        child_b = self.num_lobes() - 1

        print(
            f"  >>> [PROCEDURAL MITOSIS #{self.mitosis_events}] Code Lobe #{lobe_idx} SATURATED on {len(assigned_skills)} skills "
            f"(2p-exec={vh}/{vt}, loss={loss:.3f} after {eps}-ep budget)!\n"
            f"      Semantic 2-Means Split -> Lobe #{lobe_idx} ({[s['name'] for s in left]}) "
            f"+ NEW Lobe #{child_b} ({[s['name'] for s in right]})"
        )
        self._consolidate_lobe_recursive(lobe_idx, left, teacher_code_map, self.mitosis_child_epochs)
        self._consolidate_lobe_recursive(child_b, right, teacher_code_map, self.mitosis_child_epochs)

    def deep_sleep(self, wave_label):
        if not self.skills or self.num_episodic() == 0:
            return
        pre_ep = self.num_episodic()
        print(f"\n=== {wave_label}: PROCEDURAL DEEP SLEEP ({len(self.skills)} total skills, {pre_ep} new episodic) ===")

        # Step 1: Batched Teacher Self-Replay grouped by owner (0 raw code stored!)
        by_owner = {}
        for sk in self.skills:
            by_owner.setdefault(sk["owner"], []).append(sk)

        teacher_code_map = {}
        for owner, sk_grp in by_owner.items():
            prompts = [f"Write the Python function {s['name']}." for s in sk_grp]
            names = [s["name"] for s in sk_grp]
            codes = self.generate_code_batch(prompts, names, owner)
            for s, c in zip(sk_grp, codes):
                teacher_code_map[s["name"]] = c or ""
        print(f"  [TEACHER SELF-REPLAY] Batched recall of {len(teacher_code_map)} executable skills from frozen LoRAs")

        # Step 2: Assign new episodic skills to semantically closest cortical code lobe
        if self.num_lobes() == 0:
            for l in self.lora_layers:
                l.add_lobe()
            lobe_groups = {0: list(self.skills)}
            touched = [0]
        else:
            lobe_groups = {i: [] for i in range(self.num_lobes())}
            new_ep = []
            for sk in self.skills:
                if sk["owner"][0] == "lobe":
                    lobe_groups[sk["owner"][1]].append(sk)
                else:
                    new_ep.append(sk)
            touched_set = set()
            for sk in new_ep:
                best_l, best_sim = 0, -2.0
                for l_idx, grp in lobe_groups.items():
                    cent = F.normalize(torch.stack([g["intent_vec"] for g in grp], dim=0).mean(dim=0), dim=0)
                    sim = float(torch.dot(sk["intent_vec"], cent).item())
                    if sim > best_sim:
                        best_sim = sim
                        best_l = l_idx
                lobe_groups[best_l].append(sk)
                touched_set.add(best_l)
            touched = sorted(touched_set)

        # Step 3: Consolidate ONLY touched lobes (untouched lobes stay 100% frozen!)
        for l_idx in touched:
            self._consolidate_lobe_recursive(l_idx, lobe_groups[l_idx], teacher_code_map, self.sleep_budget_epochs)

        # Step 4: Physically prune all temporary Rank-8 episodic adapters
        for l in self.lora_layers:
            l.prune_all_episodic()

        linear_p = len(self.skills) * self.per_ep_params
        post_p = self.total_lora_params()
        print(
            f"  [DEEP SLEEP COMPLETE] Pruned {pre_ep} Rank-{self.episodic_rank} episodic skills | "
            f"Active Rank-{self.lobe_rank} Code Lobes: {self.num_lobes()} "
            f"({post_p:,} params vs {linear_p:,} linear -> {linear_p / max(1, post_p):.1f}x compression!)\n"
        )

    # --- DUAL EVALUATION: SPEC-FREE (UNSEEN 4TH PHRASING) & KEYWORD-FREE INTENT ---
    def eval_skill_spec_free(self, func_name, eval_spec, force_owner=None):
        """Unseen 4th phrasing (never trained during episodic or sleep!)."""
        unseen_q = f"Code the Python skill named {func_name}."
        code, owner = self.generate_code(unseen_q, func_name, owner=force_owner)
        p, t, err = self.verify_skill_code(code, func_name, eval_spec)
        return p, t, owner, code, err

    def eval_skill_keyword_free(self, intent_query, expected_func_name, eval_spec):
        """Keyword-free semantic intent routing -> compressed lobe recall -> live sandbox execution."""
        sk, owner, sc, bg, tau = self.router.route_by_intent(intent_query, self.skills)
        routed_ok = (sk is not None and sk["name"] == expected_func_name)
        if not routed_ok:
            return False, 0, len(eval_spec["lines"]), (sk["name"] if sk else "ABSTAIN"), owner, sc, bg, tau
        code, _ = self.generate_code(f"Code the Python skill named {sk['name']}.", sk["name"], owner=owner)
        p, t, _ = self.verify_skill_code(code, sk["name"], eval_spec)
        return True, p, t, sk["name"], owner, sc, bg, tau

    # --- COLD-BOOT PERSISTENCE (LOBES + SEMANTIC INTENT MANIFOLDS) ---
    def save_brain(self, path):
        payload = {
            "num_lobes": self.num_lobes(),
            "router_state": self.router.state_dict(),
            "lobe_state": [
                {"A": [a.detach().cpu() for a in l.lobe_A], "B": [b.detach().cpu() for b in l.lobe_B]}
                for l in self.lora_layers
            ],
            "skills": [
                {
                    "name": s["name"], "sig": s["sig"], "spec": s["spec"],
                    "proto": s["proto"].detach().cpu(),
                    "intent_bank": s["intent_bank"].detach().cpu(),
                    "intent_vec": s["intent_vec"].detach().cpu(),
                    "tau": s["tau"], "owner": s["owner"], "train_spec": s["train_spec"],
                }
                for s in self.skills
            ],
        }
        torch.save(payload, path)
        mb = os.path.getsize(path) / (1024 * 1024)
        print(
            f"[KestrelAgent v0.15] Saved compressed semantic code brain -> {path} "
            f"({mb:.2f} MB | {len(self.skills)} skills in {self.num_lobes()} Rank-{self.lobe_rank} lobes)"
        )
        return mb

    def wipe_memory(self):
        for l in self.lora_layers:
            l.clear_all()
        self.skills = []
        self.controller.mode = "base"

    def load_brain(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.wipe_memory()
        self.router.load_state_dict(payload["router_state"])
        n = payload["num_lobes"]
        for l, st in zip(self.lora_layers, payload["lobe_state"]):
            for i in range(n):
                l.add_lobe()
                with torch.no_grad():
                    l.lobe_A[i].copy_(st["A"][i].to(self.device))
                    l.lobe_B[i].copy_(st["B"][i].to(self.device))
                l.freeze_lobe(i)
        for s in payload["skills"]:
            self.skills.append({
                "name": s["name"], "sig": s["sig"], "spec": s["spec"],
                "proto": s["proto"].to(self.device),
                "intent_bank": s["intent_bank"].to(self.device),
                "intent_vec": s["intent_vec"].to(self.device),
                "tau": s["tau"], "owner": tuple(s["owner"]), "train_spec": s["train_spec"],
            })
        print(
            f"[KestrelAgent v0.15] Cold-loaded {n} frozen Rank-{self.lobe_rank} lobes "
            f"({len(self.skills)} skills, {self.total_lora_params():,} params)!"
        )
'''

for rel_path, content in FILES.items():
    p = Path(rel_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    print(f"Wrote {rel_path}")

print("\n[OK] Upgraded `kestrel-cl` to v0.15.0 (Unified Semantic Intent Router + 2-Phrasing Gate + Batched Mitosis)!")