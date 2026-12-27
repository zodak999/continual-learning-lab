"""
KestrelBrain v0.19.2: Unified 7B Live Conversational Continual Intelligence Engine.
  - Weight-Level Selective Unlearning (`/forget` + natural language): scrubs target gradients from
    frozen Fact/Code Lobes via sibling Teacher Self-Replay, or reclaims empty lobes outright
  - 4-bit NF4 Quantization (`load_in_4bit=True` or `"auto"`) with fast consumer-GPU batching
  - Self-Healing Deep Sleep & 2-Means Mitosis
  - Cortical In-Place Reconsolidation + Two-Stage Semantic Routing + 7B Reranker Fallback
"""
import ast
import gc
import json
import os
import re
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import StoppingCriteria, StoppingCriteriaList, AutoModelForCausalLM, AutoTokenizer
from kestrel.backbone import (
    build_backbone_fingerprint,
    choose_load_strategy,
    compute_tap_indices,
    detect_target_modules,
    format_chat_prompt,
    get_eos_token_ids,
    get_input_device,
    get_text_config,
    is_excluded_modality_module,
    load_backbone_and_tokenizer,
    strip_thinking_blocks,
)

from .lora import KestrelUnifiedLoRALinear, UnifiedLoRAController
import threading
import time
from .gate import NeuralIntentGate, install_embed_cache
from .router import SemanticIntentRouter
from .sandbox import execute_skill_call, extract_python_module, verify_io_cases, find_called_helpers


def _parse_json_block(raw):
    m = re.search(r"\{.*\}", (raw or "").strip(), flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _keywords_present(text, keywords):
    low = (text or "").lower()
    return all(str(k).lower() in low for k in keywords)


def _count_sig_params(signature):
    try:
        tree = ast.parse(f"{signature.strip()}\n    pass")
        fn = tree.body[0]
        if isinstance(fn, ast.FunctionDef):
            return len(fn.args.args)
    except Exception:
        pass
    return None


def _normalize_call_args(signature, raw_args, train_cases=None):
    if not isinstance(raw_args, list):
        raw_args = [raw_args]
    n_params = _count_sig_params(signature)
    if n_params == 1:
        expects_seq = None
        if train_cases and len(train_cases[0][0]) == 1:
            expects_seq = isinstance(train_cases[0][0][0], (list, tuple, set, dict))
        if expects_seq is True:
            if len(raw_args) != 1 or not isinstance(raw_args[0], (list, tuple, set, dict)):
                return [raw_args]
        elif expects_seq is False:
            while len(raw_args) == 1 and isinstance(raw_args[0], list) and len(raw_args[0]) == 1:
                raw_args = raw_args[0]
        elif len(raw_args) != 1:
            return [raw_args]
    return raw_args


def _is_grounded_in_message(answer, user_msg):
    """Ensure extracted memory values actually came from what the user said."""
    msg_low = user_msg.lower()
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "your",
        "have", "are", "was", "were", "user", "likes", "loves",
    }
    toks = [
        w for w in re.findall(r"[a-z0-9_-]+", answer.lower())
        if (len(w) >= 3 or w.isdigit()) and w not in stop
    ]
    if not toks:
        return True
    return any(t in msg_low for t in toks)



class _CodeBlockStopper(StoppingCriteria):
    """Stops greedy weight recall immediately once the target Python `def` block closes."""
    def __init__(self, tokenizer, prompt_len, func_name, eos_ids=(), check_every=4):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.eos_ids = set(eos_ids or ())
        self.check_every = check_every
        self._def_re = re.compile(rf"(?:^|\n)def\s+{re.escape(func_name)}\s*\([^\n]*\)\s*(?:->\s*[^\n:]+)?\s*:")

    def __call__(self, input_ids, scores, **kwargs):
        if self.eos_ids and int(input_ids[0, -1].item()) in self.eos_ids:
            return True
        gen_len = input_ids.shape[1] - self.prompt_len
        if gen_len < 12 or (gen_len % self.check_every != 0):
            return False
        text = self.tokenizer.decode(input_ids[0, self.prompt_len:], skip_special_tokens=True).replace("\r\n", "\n")
        m = self._def_re.search(text)
        if not m:
            return False
        lines = text[m.end():].split("\n")
        seen_body, blanks = False, 0
        for ln in lines[1:]:
            if not ln.strip():
                if seen_body:
                    blanks += 1
                    if blanks >= 2:
                        return True
            elif ln.startswith((" ", "\t")):
                seen_body, blanks = True, 0
            else:
                if seen_body:
                    return True
        return False


class _BatchCodeStopper(StoppingCriteria):
    """Stops a left-padded batch as soon as EVERY skill in the batch has closed its `def` block."""
    def __init__(self, tokenizer, prompt_len, func_names, eos_ids=(), check_every=5):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.eos_ids = set(eos_ids or ())
        self.check_every = check_every
        self.done = [False] * len(func_names)
        self._res = [
            re.compile(rf"(?:^|\n)def\s+{re.escape(fn)}\s*\([^\n]*\)\s*(?:->\s*[^\n:]+)?\s*:")
            for fn in func_names
        ]

    def __call__(self, input_ids, scores, **kwargs):
        gen_len = input_ids.shape[1] - self.prompt_len
        if gen_len < 10:
            return False
        check_text = (gen_len % self.check_every == 0)
        for j in range(len(self.done)):
            if self.done[j]:
                continue
            if self.eos_ids and int(input_ids[j, -1].item()) in self.eos_ids:
                self.done[j] = True
                continue
            if not check_text:
                continue
            text = self.tokenizer.decode(input_ids[j, self.prompt_len:], skip_special_tokens=True).replace("\r\n", "\n")
            m = self._res[j].search(text)
            if not m:
                continue
            lines = text[m.end():].split("\n")
            seen_body, blanks = False, 0
            for ln in lines[1:]:
                if not ln.strip():
                    if seen_body:
                        blanks += 1
                        if blanks >= 2:
                            self.done[j] = True
                            break
                elif ln.startswith((" ", "\t")):
                    seen_body, blanks = True, 0
                else:
                    if seen_body:
                        self.done[j] = True
                        break
        return all(self.done)


class _FactStopper(StoppingCriteria):
    """Stops single-fact recall once a blank line or next prompt header begins."""
    def __init__(self, tokenizer, prompt_len, eos_ids=(), check_every=4):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.eos_ids = set(eos_ids or ())
        self.check_every = check_every

    def __call__(self, input_ids, scores, **kwargs):
        if self.eos_ids and int(input_ids[0, -1].item()) in self.eos_ids:
            return True
        gen_len = input_ids.shape[1] - self.prompt_len
        if gen_len < 6 or (gen_len % self.check_every != 0):
            return False
        text = self.tokenizer.decode(input_ids[0, self.prompt_len:], skip_special_tokens=True)
        return ("\n\n" in text) or ("\nMemory Query:" in text) or ("\nUser:" in text)


class _BatchFactStopper(StoppingCriteria):
    """Stops a left-padded fact recall batch once every row finishes its fact line."""
    def __init__(self, tokenizer, prompt_len, batch_size, eos_ids=(), check_every=4):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.eos_ids = set(eos_ids or ())
        self.check_every = check_every
        self.done = [False] * batch_size

    def __call__(self, input_ids, scores, **kwargs):
        gen_len = input_ids.shape[1] - self.prompt_len
        if gen_len < 6:
            return False
        check_text = (gen_len % self.check_every == 0)
        for j in range(len(self.done)):
            if self.done[j]:
                continue
            if self.eos_ids and int(input_ids[j, -1].item()) in self.eos_ids:
                self.done[j] = True
                continue
            if check_text:
                text = self.tokenizer.decode(input_ids[j, self.prompt_len:], skip_special_tokens=True)
                if ("\n\n" in text) or ("\nMemory Query:" in text) or ("\nUser:" in text):
                    self.done[j] = True
        return all(self.done)


class KestrelBrain:
    def __init__(
        self,
        model_id="Qwen/Qwen2.5-7B-Instruct",
        checkpoint_path=None,
        load_in_4bit="auto",
        episodic_rank=8,
        fact_rank=2,
        code_rank=2,
        target_modules=("q_proj", "v_proj"),
        sleep_budget_epochs=22,
        mitosis_child_epochs=38,
        lr_episodic=1.4e-3,
        lr_lobe=2.4e-3,
        auto_sleep_threshold=0,
        multi_gpu="auto",
        trust_remote_code=False,
    ):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            gpu_name, self.dtype = "CPU", torch.float32

        from transformers import AutoConfig
        hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        strategy = choose_load_strategy(
            model_id,
            config=hf_config,
            load_in_4bit=load_in_4bit,
            multi_gpu=multi_gpu,
        )

        if strategy["use_4bit"]:
            try:
                import bitsandbytes  # noqa: F401
                from transformers import BitsAndBytesConfig  # noqa: F401
            except ImportError as exc:
                if load_in_4bit is True:
                    raise ImportError(
                        "4-bit NF4 requires `bitsandbytes` and `accelerate`. "
                        "Run: pip install bitsandbytes accelerate"
                    ) from exc
                print("[KestrelBrain] bitsandbytes not installed; disabling auto 4-bit.", flush=True)
                strategy["use_4bit"] = False

        self.model_id = model_id
        self.checkpoint_path = checkpoint_path
        self.load_in_4bit = bool(strategy["use_4bit"])
        self.load_strategy = strategy
        self.episodic_rank = episodic_rank
        self.fact_rank = fact_rank
        self.code_rank = code_rank
        self.sleep_budget_epochs = sleep_budget_epochs
        self.mitosis_child_epochs = mitosis_child_epochs
        self.lr_episodic = lr_episodic
        self.lr_lobe = lr_lobe
        self.auto_sleep_threshold = auto_sleep_threshold

        self.use_grad_ckpt = bool(strategy["use_grad_ckpt"])
        self.micro_batch_size = int(strategy["micro_batch_size"])
        self.wake_batch_k = 3 if self.use_grad_ckpt else 4

        precision_tag = f"4-bit NF4 (compute={self.dtype})" if self.load_in_4bit else str(self.dtype)
        gpu_tag = (
            f"{strategy['num_gpus']}x GPU ({strategy['total_vram_gb']:.1f} GB total, sharded={strategy['is_sharded']})"
            if strategy["num_gpus"] > 1
            else f"{gpu_name} ({strategy['gpu0_vram_gb']:.1f} GB)"
        )
        print(
            f"[KestrelBrain v0.20.0] Loading {model_id} (~{strategy['param_b']:.1f}B) on {gpu_tag} "
            f"[{precision_tag}] | grad_ckpt={self.use_grad_ckpt}, mb={self.micro_batch_size}...",
            flush=True,
        )

        self.model, self.tokenizer, _ = load_backbone_and_tokenizer(
            model_id,
            dtype=self.dtype,
            strategy=strategy,
            trust_remote_code=trust_remote_code,
        )
        if self.tokenizer.pad_token_id is None:
            eos = self.tokenizer.eos_token_id
            self.tokenizer.pad_token_id = eos[0] if isinstance(eos, (list, tuple)) else eos

        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()
        if hasattr(self.model, "generation_config") and self.model.generation_config is not None:
            for attr in ("temperature", "top_p", "top_k"):
                if hasattr(self.model.generation_config, attr):
                    setattr(self.model.generation_config, attr, None)
        if self.use_grad_ckpt and hasattr(self.model, "enable_input_require_grads"):
            self.model.enable_input_require_grads()

        self.input_device = get_input_device(self.model, self.device)
        self.eos_token_id = get_eos_token_ids(self.model, self.tokenizer)
        self.base_params = sum(
            p.numel() * (2 if getattr(p, "quant_state", None) is not None else 1)
            for p in self.model.parameters()
        )

        pref_targets = ("q_proj", "v_proj") if target_modules == "auto" else tuple(target_modules)
        self.target_modules = detect_target_modules(self.model, preferred=pref_targets)
        target_modules = self.target_modules

        self.controller = UnifiedLoRAController()
        self.lora_layers = []
        for mod_name, module in self.model.named_modules():
            if mod_name and is_excluded_modality_module(mod_name):
                continue
            for attr in self.target_modules:
                if hasattr(module, attr):
                    child_name = f"{mod_name}.{attr}" if mod_name else attr
                    if is_excluded_modality_module(child_name):
                        continue
                    layer = getattr(module, attr)
                    if isinstance(layer, nn.Linear) or "Linear4bit" in type(layer).__name__:
                        wrapped = KestrelUnifiedLoRALinear(
                            layer, self.controller,
                            episodic_rank=episodic_rank, fact_rank=fact_rank, code_rank=code_rank,
                        )
                        setattr(module, attr, wrapped)
                        self.lora_layers.append(wrapped)

        assert len(self.lora_layers) > 0, f"No LoRA layers wrapped for target_modules={self.target_modules}"
        tc = get_text_config(self.model.config)
        self.tap_layers = compute_tap_indices(int(getattr(tc, "num_hidden_layers", 28) or 28))
        self.backbone_fingerprint = build_backbone_fingerprint(
            self.model, self.model_id, self.tap_layers, self.target_modules
        )
        print(
            f"[KestrelBrain v0.20.0] Wrapped {len(self.lora_layers)} text layers ({self.target_modules}) | "
            f"Router taps={self.tap_layers} | Input device={self.input_device}",
            flush=True,
        )

        self.router = install_embed_cache(
            SemanticIntentRouter(self.model, self.tokenizer, self.controller, self.device, tap_layers=self.tap_layers)
        )
        self.intent_gate = NeuralIntentGate(self.router, device=self.device)

        self.facts = []
        self.skills = []
        self.history = []
        self.mitosis_events = {"fact": 0, "code": 0}
        self.reconsolidation_events = 0
        self.unlearning_events = 0

        self.per_ep_params = sum(episodic_rank * (l.in_features + l.out_features) for l in self.lora_layers)
        self.per_fact_params = sum(fact_rank * (l.in_features + l.out_features) for l in self.lora_layers)
        self.per_code_params = sum(code_rank * (l.in_features + l.out_features) for l in self.lora_layers)

        vram_used = (torch.cuda.memory_allocated() / (1024 ** 3)) if self.device == "cuda" else 0.0
        print(
            f"[KestrelBrain v0.20.0] Ready | Base: {self.base_params:,} params ({precision_tag}) | VRAM: {vram_used:.2f} GB\n"
            f"  Layers: {len(self.lora_layers)} | Episodic Rank-{episodic_rank}: +{self.per_ep_params:,} ({100.0 * self.per_ep_params / self.base_params:.4f}%) | "
            f"Lobe Rank-{fact_rank}: +{self.per_fact_params:,} ({100.0 * self.per_fact_params / self.base_params:.4f}%)\n"
            f"  Two-Stage Semantic Router + Weight-Level Unlearning ready | Auto-Checkpoint: {checkpoint_path or 'manual'}\n",
            flush=True,
        )

    def _set_grad_ckpt(self, enabled):
        if not self.use_grad_ckpt:
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            if enabled:
                if hasattr(self.model, "activation_checkpointing_enable"):
                    self.model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
                else:
                    self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                if hasattr(self.model, "activation_checkpointing_disable"):
                    self.model.activation_checkpointing_disable()
                else:
                    self.model.gradient_checkpointing_disable()

    def counts(self):
        return {
            "episodic": self.lora_layers[0].count_slots("episodic"),
            "fact_lobes": self.lora_layers[0].count_slots("fact"),
            "code_lobes": self.lora_layers[0].count_slots("code"),
            "facts": len(self.facts),
            "skills": len(self.skills),
        }

    def total_lora_params(self):
        c = self.counts()
        return (
            c["episodic"] * self.per_ep_params
            + c["fact_lobes"] * self.per_fact_params
            + c["code_lobes"] * self.per_code_params
        )

    def _auto_checkpoint(self, reason="checkpoint"):
        if self.checkpoint_path:
            self.save_brain(self.checkpoint_path, quiet_prefix=f"AUTO-SAVE ({reason})")

    def _chat_base(self, messages, max_new_tokens=220, do_sample=False, temperature=0.6):
        self.controller.mode = "base"
        self.controller.active_idx = -1
        self.controller.training_mode = False
        chat = format_chat_prompt(self.tokenizer, messages, add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(chat, return_tensors="pt").to(self.input_device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=do_sample,
                temperature=(temperature if do_sample else None),
                top_p=(0.92 if do_sample else None),
                eos_token_id=self.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        raw = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return strip_thinking_blocks(raw)

    # ==========================================================================
    # STAGE 2: 7B TOP-3 SEMANTIC RERANKER
    # ==========================================================================
    def _rerank_skill(self, user_msg, candidates):
        if not candidates:
            return None
        # Cosine fast-path: skip ~500ms LLM rerank when top skill has clear margin
        top_e, top_sc, top_tau = candidates[0]
        sec_sc = candidates[1][1] if len(candidates) > 1 else 0.0
        if top_sc >= max(top_tau + 0.16, 0.58) and (len(candidates) == 1 or (top_sc - sec_sc) >= 0.08):
            return candidates[0]
        opts = "\n".join(
            f"{i + 1}. {e['name']} ({e['sig']}) — {e['spec']}"
            for i, (e, _, _) in enumerate(candidates)
        )
        raw = self._chat_base(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a precise tool router. Given a user message and candidate Python tools, "
                        "pick the SINGLE tool number whose exact computation the user wants to run right now. "
                        "Pay strict attention to subtle differences (e.g. volume vs surface area, min vs max). "
                        "Reply with ONLY a single integer: 1, 2, 3, or 0 if NONE match."
                    ),
                },
                {"role": "user", "content": f"User message: {user_msg}\n\nCandidates:\n0. NONE\n{opts}\n\nExact matching number:"},
            ],
            max_new_tokens=8,
        )
        m = re.search(r"\b(\d+)\b", raw)
        if not m:
            return None
        pick = int(m.group(1))
        return candidates[pick - 1] if 1 <= pick <= len(candidates) else None

    def _rerank_facts(self, user_msg, candidates):
        if not candidates:
            return []
        # Cosine fast-path: skip ~600ms LLM rerank on unambiguous personal fact hits
        top_e, top_sc, top_tau = candidates[0]
        sec_sc = candidates[1][1] if len(candidates) > 1 else 0.0
        if top_sc >= max(top_tau + 0.18, 0.58) and (len(candidates) == 1 or (top_sc - sec_sc) >= 0.08):
            return [candidates[0]]
        opts = "\n".join(f"{i + 1}. [{e['topic']}] {e['question']}" for i, (e, _, _) in enumerate(candidates))
        raw = self._chat_base(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a precise personal-memory router. Select ONLY the candidate personal memory IDs "
                        "directly needed to answer the user's message. For general knowledge questions (capitals, math, "
                        "science, planets) or unrelated chat, return an empty list. "
                        "Output ONLY JSON: {\"ids\": [1]} or {\"ids\": []}."
                    ),
                },
                {"role": "user", "content": f"User message: {user_msg}\n\nCandidate memories:\n{opts}\n\nJSON:"},
            ],
            max_new_tokens=32,
        )
        parsed = _parse_json_block(raw)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("ids"), list):
            return []
        picked, seen = [], set()
        for raw_id in parsed["ids"]:
            if isinstance(raw_id, int) and 1 <= raw_id <= len(candidates) and raw_id not in seen:
                seen.add(raw_id)
                picked.append(candidates[raw_id - 1])
        return picked[:2]

    # ==========================================================================
    # PURE NEURAL RECALL FROM FROZEN LoRA WEIGHTS + SELF-HEAL HELPER
    # ==========================================================================
    def _all_eos_ids(self):
        ids = []
        raw_eos = self.eos_token_id
        if isinstance(raw_eos, (list, tuple, set)):
            ids.extend(int(x) for x in raw_eos if x is not None)
        elif raw_eos is not None:
            ids.append(int(raw_eos))
        tok_eos = getattr(self.tokenizer, "eos_token_id", None)
        if tok_eos is not None and int(tok_eos) not in ids:
            ids.append(int(tok_eos))
        for special in ("<|im_end|>", "<|endoftext|>", "<end_of_turn>"):
            sid = self.tokenizer.convert_tokens_to_ids(special)
            if isinstance(sid, int) and sid >= 0 and sid != getattr(self.tokenizer, "unk_token_id", -1) and sid not in ids:
                ids.append(sid)
        return ids or self.eos_token_id

    def _ensure_bg_state(self):
        if not hasattr(self, "_bg_lock"):
            self._bg_lock = threading.Lock()
        if not hasattr(self, "_staging_facts"):
            self._staging_facts = {}
        if not hasattr(self, "_bg_threads"):
            self._bg_threads = []

    def flush_background_writes(self, timeout=180):
        """Wait for all queued background LoRA writes to finish converging."""
        self._ensure_bg_state()
        for t in list(self._bg_threads):
            t.join(timeout=timeout)
        self._bg_threads = [t for t in self._bg_threads if t.is_alive()]

    def recall_fact_from_weights(self, fact_entry, phrasing=None, owner_override=None):
        mode, idx = owner_override or fact_entry["owner"]
        self.controller.mode = mode
        self.controller.active_idx = idx
        self.controller.training_mode = False
        prompt = phrasing or f"Memory Query: {fact_entry['question']}\nMemory Recall:"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        eos_ids = self._all_eos_ids()
        p_len = inputs["input_ids"].shape[1]
        stopper = StoppingCriteriaList([_FactStopper(self.tokenizer, p_len, eos_ids=eos_ids)])
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=56, do_sample=False, use_cache=True,
                eos_token_id=eos_ids, pad_token_id=self.tokenizer.pad_token_id,
                stopping_criteria=stopper,
            )
        txt = self.tokenizer.decode(out_ids[0][p_len:], skip_special_tokens=True).strip()
        return txt.split("\n\n")[0].split("\nMemory Query:")[0].strip()

    def recall_skill_from_weights(self, skill_entry, phrasing=None, owner_override=None):
        mode, idx = owner_override or skill_entry["owner"]
        self.controller.mode = mode
        self.controller.active_idx = idx
        self.controller.training_mode = False
        q = phrasing or f"Write the Python function {skill_entry['name']}."
        prompt = f"Task: {q}\nCode:\n"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        eos_ids = self._all_eos_ids()
        p_len = inputs["input_ids"].shape[1]
        stopper = StoppingCriteriaList([_CodeBlockStopper(self.tokenizer, p_len, skill_entry["name"], eos_ids=eos_ids)])
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=200, do_sample=False, use_cache=True,
                eos_token_id=eos_ids, pad_token_id=self.tokenizer.pad_token_id,
                stopping_criteria=stopper,
            )
        raw = self.tokenizer.decode(out_ids[0][p_len:], skip_special_tokens=True)
        return extract_python_module(raw, skill_entry["name"])

    def _batch_recall_facts(self, entries, prompts, owner_override, batch_size=8):
        """Pure weight-level batched left-padded fact recall for fast Deep Sleep verification."""
        mode, idx = owner_override
        self.controller.mode = mode
        self.controller.active_idx = idx
        self.controller.training_mode = False
        eos_ids = self._all_eos_ids()
        old_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        results = []
        try:
            for s in range(0, len(prompts), batch_size):
                chunk_p = prompts[s:s + batch_size]
                inputs = self.tokenizer(chunk_p, return_tensors="pt", padding=True).to(self.device)
                p_len = inputs["input_ids"].shape[1]
                stopper = StoppingCriteriaList([_BatchFactStopper(self.tokenizer, p_len, len(chunk_p), eos_ids=eos_ids)])
                with torch.no_grad():
                    out_ids = self.model.generate(
                        **inputs, max_new_tokens=56, do_sample=False, use_cache=True,
                        eos_token_id=eos_ids, pad_token_id=self.tokenizer.pad_token_id,
                        stopping_criteria=stopper,
                    )
                for j in range(len(chunk_p)):
                    txt = self.tokenizer.decode(out_ids[j][p_len:], skip_special_tokens=True).strip()
                    results.append(txt.split("\n\n")[0].split("\nMemory Query:")[0].strip())
        finally:
            self.tokenizer.padding_side = old_side
        return results

    def _batch_recall_skills(self, entries, prompts, owner_override, batch_size=8):
        """Pure weight-level batched left-padded skill recall for fast Deep Sleep verification."""
        mode, idx = owner_override
        self.controller.mode = mode
        self.controller.active_idx = idx
        self.controller.training_mode = False
        eos_ids = self._all_eos_ids()
        old_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        results = []
        try:
            for s in range(0, len(prompts), batch_size):
                chunk_e = entries[s:s + batch_size]
                chunk_p = prompts[s:s + batch_size]
                inputs = self.tokenizer(chunk_p, return_tensors="pt", padding=True).to(self.device)
                p_len = inputs["input_ids"].shape[1]
                stopper = StoppingCriteriaList([
                    _BatchCodeStopper(self.tokenizer, p_len, [e["name"] for e in chunk_e], eos_ids=eos_ids)
                ])
                with torch.no_grad():
                    out_ids = self.model.generate(
                        **inputs, max_new_tokens=200, do_sample=False, use_cache=True,
                        eos_token_id=eos_ids, pad_token_id=self.tokenizer.pad_token_id,
                        stopping_criteria=stopper,
                    )
                for j, e in enumerate(chunk_e):
                    raw = self.tokenizer.decode(out_ids[j][p_len:], skip_special_tokens=True)
                    results.append(extract_python_module(raw, e["name"]))
        finally:
            self.tokenizer.padding_side = old_side
        return results

    def _recall_verified_skill_code(self, skill_entry):
        recalled = self.recall_skill_from_weights(skill_entry) or ""
        if verify_io_cases(recalled, skill_entry["name"], skill_entry["train_cases"], helper_codes=self._resolve_skill_helpers(skill_entry))[0] != len(skill_entry["train_cases"]):
            recalled = self.recall_skill_from_weights(
                skill_entry, phrasing=f"Implement {skill_entry['name']} in Python."
            ) or ""
        if verify_io_cases(recalled, skill_entry["name"], skill_entry["train_cases"], helper_codes=self._resolve_skill_helpers(skill_entry))[0] != len(skill_entry["train_cases"]):
            cand_raw = self._chat_base(
                [
                    {"role": "system", "content": "You write concise, bug-free Python functions. Output code only."},
                    {
                        "role": "user",
                        "content": (
                            f"Write a concise, bug-free Python function with exact signature `{skill_entry['sig']}`.\n"
                            f"Specification: {skill_entry['spec']}\n"
                            "Output ONLY the Python function (and any needed stdlib import)."
                        ),
                    },
                ],
                max_new_tokens=220,
            )
            healed = extract_python_module(cand_raw, skill_entry["name"])
            if verify_io_cases(healed, skill_entry["name"], skill_entry["train_cases"], helper_codes=self._resolve_skill_helpers(skill_entry))[0] == len(skill_entry["train_cases"]):
                print(f"  [SELF-HEAL] Repaired drifted teacher code for `{skill_entry['name']}`.", flush=True)
                recalled = healed
        return recalled

    # ==========================================================================
    # MICRO-BATCHED TRAINING ENGINE
    # ==========================================================================
    def _build_fact_pairs(self, topic, question, answer):
        prompts = [
            f"Memory Query: {question}\nMemory Recall:",
            f"Recall stored memory for: {question}\nMemory Recall:",
            f"What is remembered about {topic}?\nMemory Recall:",
        ]
        return [(p, f" {answer.strip()}") for p in prompts]

    def _build_skill_pairs(self, func_name, code):
        prompts = [
            f"Write the Python function {func_name}.",
            f"Implement {func_name} in Python.",
            f"Provide the Python implementation of the skill called {func_name}.",
        ]
        return [(f"Task: {q}\nCode:\n", code) for q in prompts]

    def _train_slot(self, bank_name, idx, pref_tgt_pairs, epochs, lr, verify_fn=None):
        params = [p for l in self.lora_layers for p in l.slot_params(bank_name, idx)]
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

        final_loss, verified_ok = 0.0, False
        v_hits, v_tot = 0, 0

        self._set_grad_ckpt(True)
        try:
            for ep in range(epochs):
                self.controller.mode = bank_name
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

                if verify_fn and final_loss < 0.025 and (ep + 1) >= 6 and ((ep + 1) % 4 == 0 or final_loss < 0.006):
                    self._set_grad_ckpt(False)
                    v_hits, v_tot = verify_fn(bank_name, idx)
                    if v_hits == v_tot:
                        verified_ok = True
                        break
                    self._set_grad_ckpt(True)
        finally:
            self.controller.training_mode = False
            self._set_grad_ckpt(False)

        if verify_fn and not verified_ok:
            v_hits, v_tot = verify_fn(bank_name, idx)

        del micro_batches, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return ep + 1, final_loss, v_hits, v_tot

    # ==========================================================================
    # DECLARATIVE LEARNING + CORTICAL IN-PLACE RECONSOLIDATION
    # ==========================================================================
    def _find_matching_fact_for_update(self, topic, question, user_msg, allow_fuzzy=True):
        if not self.facts:
            return None
        for f in self.facts:
            if f["topic"].lower() == topic.lower():
                return f
        if not allow_fuzzy:
            return None

        q_emb = self.router.embed_intent(f"{question} {user_msg}")
        scored = sorted(
            [(f, self.router._top_k_sim(q_emb, f["intent_bank"], k=3)) for f in self.facts],
            key=lambda x: x[1], reverse=True,
        )[:3]
        top_cands = [f for f, sc in scored if sc >= 0.25]
        if not top_cands:
            return None

        opts = "\n".join(f"{i + 1}. [{f['topic']}] {f['question']}" for i, f in enumerate(top_cands))
        raw = self._chat_base(
            [
                {"role": "system", "content": "Pick the single existing memory number that the new statement explicitly updates or corrects, or 0 if it is a different/new memory. Reply with ONLY an integer."},
                {"role": "user", "content": f"New statement: {user_msg}\n\nExisting memories:\n0. NEW UNRELATED MEMORY\n{opts}\n\nMatching number:"},
            ],
            max_new_tokens=8,
        )
        m = re.search(r"\b(\d+)\b", raw)
        if m:
            pick = int(m.group(1))
            if 1 <= pick <= len(top_cands):
                return top_cands[pick - 1]
        return None

    def _sanitize_keywords(self, answer, verify_keywords):
        ans_low = answer.lower()
        kws = [str(k).strip() for k in (verify_keywords or []) if str(k).strip() and str(k).strip().lower() in ans_low]
        if not kws:
            stop = {"the", "and", "for", "with", "that", "this", "from", "set", "are", "was", "port", "running"}
            toks = [w for w in re.findall(r"[A-Za-z0-9_-]+", answer) if (len(w) >= 3 or w.isdigit()) and w.lower() not in stop]
            kws = toks[:4] if toks else [answer.strip()]
        return kws

    def learn_or_reconsolidate_fact(self, topic, question, answer, verify_keywords, user_msg="", is_correction=False):
        answer = answer.strip()
        kws = self._sanitize_keywords(answer, verify_keywords)

        existing = self._find_matching_fact_for_update(topic, question, user_msg or question, allow_fuzzy=is_correction)
        intent_bank, intent_vec, tau = self.router.dream_intent_bank(topic, question, kind="fact", n_dreams=6)

        if existing is None:
            for l in self.lora_layers:
                l.add_slot("episodic")
            ep_idx = self.lora_layers[0].count_slots("episodic") - 1
            entry = {
                "topic": topic, "question": question, "verify_keywords": kws,
                "intent_bank": intent_bank, "intent_vec": intent_vec, "tau": tau,
                "owner": ("episodic", ep_idx),
            }
            pairs = self._build_fact_pairs(topic, question, answer)

            def _verify_fact(m, i):
                r1 = self.recall_fact_from_weights(entry, None, (m, i))
                r2 = self.recall_fact_from_weights(entry, f"Provide the saved memory for: {question}\nMemory Recall:", (m, i))
                return int(_keywords_present(r1, kws) and _keywords_present(r2, kws)), 1

            eps, loss, vh, vt = self._train_slot("episodic", ep_idx, pairs, epochs=28, lr=self.lr_episodic, verify_fn=_verify_fact)
            for l in self.lora_layers:
                l.freeze_slot("episodic", ep_idx)
            self.facts.append(entry)
            return f"LEARNED FACT `{topic}` -> Episodic #{ep_idx} ({eps} eps, loss={loss:.3f}, gen-gate={vh}/{vt}, kws={kws}, tau={tau:.2f})"

        self.reconsolidation_events += 1
        owner_mode, owner_idx = existing["owner"]
        existing.update({
            "question": question, "verify_keywords": kws,
            "intent_bank": intent_bank, "intent_vec": intent_vec, "tau": tau,
        })

        if owner_mode == "episodic":
            for l in self.lora_layers:
                l.reset_slot("episodic", owner_idx)
            pairs = self._build_fact_pairs(existing["topic"], question, answer)
            eps, loss, vh, vt = self._train_slot(
                "episodic", owner_idx, pairs, epochs=28, lr=self.lr_episodic,
                verify_fn=lambda m, i: (int(_keywords_present(self.recall_fact_from_weights(existing, None, (m, i)), kws)), 1),
            )
            for l in self.lora_layers:
                l.freeze_slot("episodic", owner_idx)
            return f"RECONSOLIDATED EPISODIC FACT `{existing['topic']}` in-place (Slot #{owner_idx}, 0 bloat | {eps} eps, verify={vh}/{vt})"

        siblings = [f for f in self.facts if f["owner"] == (owner_mode, owner_idx)]
        replay_map = {
            f["topic"]: (answer if f is existing else self.recall_fact_from_weights(f))
            for f in siblings
        }

        for l in self.lora_layers:
            l.reset_slot("fact", owner_idx)
        pairs = []
        for f in siblings:
            pairs.extend(self._build_fact_pairs(f["topic"], f["question"], replay_map[f["topic"]]))

        def _verify_lobe(m, i):
            ok = sum(int(_keywords_present(self.recall_fact_from_weights(f, None, (m, i)), f["verify_keywords"])) for f in siblings)
            return ok, len(siblings)

        eps, loss, vh, vt = self._train_slot("fact", owner_idx, pairs, epochs=self.mitosis_child_epochs, lr=self.lr_lobe, verify_fn=_verify_lobe)
        for l in self.lora_layers:
            l.freeze_slot("fact", owner_idx)
        self._auto_checkpoint(f"reconsolidate:{existing['topic']}")
        return (
            f"CORTICAL RECONSOLIDATION `{existing['topic']}` inside FACT LOBE #{owner_idx} "
            f"(0 bloat, {len(siblings) - 1} sibling(s) preserved via self-replay | {eps} eps, verify={vh}/{vt})"
        )

    # ==========================================================================
    # WEIGHT-LEVEL SELECTIVE UNLEARNING (RIGHT TO BE FORGOTTEN)
    # ==========================================================================
    def _find_target_to_forget(self, target_query):
        q_clean = re.sub(r"[`'\"?.,!]", "", (target_query or "").strip()).lower()
        if not q_clean:
            return None, None

        # 1. Exact topic or skill name match
        for f in self.facts:
            if f["topic"].lower() == q_clean:
                return "fact", f
        for s in self.skills:
            if s["name"].lower() == q_clean:
                return "skill", s

        # 2. Substring match on topic/skill name
        for f in self.facts:
            if f["topic"].lower() in q_clean or f["topic"].replace("_", " ").lower() in q_clean:
                return "fact", f
        for s in self.skills:
            if s["name"].lower() in q_clean or s["name"].replace("_", " ").lower() in q_clean:
                return "skill", s

        # 3. Neural Top-K + 7B reranker selection across both Facts and Skills
        cands = []
        q_emb = self.router.embed_intent(target_query)
        if self.facts:
            f_scored = sorted(
                [("fact", f, self.router._top_k_sim(q_emb, f["intent_bank"], k=3)) for f in self.facts],
                key=lambda x: x[2], reverse=True,
            )[:4]
            cands.extend([x for x in f_scored if x[2] >= 0.18])
        if self.skills:
            s_scored = sorted(
                [("skill", s, self.router._top_k_sim(q_emb, s["intent_bank"], k=3)) for s in self.skills],
                key=lambda x: x[2], reverse=True,
            )[:4]
            cands.extend([x for x in s_scored if x[2] >= 0.18])
        if not cands:
            return None, None

        cands = sorted(cands, key=lambda x: x[2], reverse=True)[:6]
        lines = []
        for i, (kind, e, _) in enumerate(cands, 1):
            if kind == "fact":
                lines.append(f"{i}. [FACT: {e['topic']}] {e['question']}")
            else:
                lines.append(f"{i}. [SKILL: {e['name']}] {e['sig']} — {e['spec']}")

        raw = self._chat_base(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a precise unlearning target selector. Pick the SINGLE stored memory or skill "
                        "number the user wants to forget/delete, or 0 if NONE clearly match. "
                        "Reply with ONLY a single integer."
                    ),
                },
                {"role": "user", "content": f"Forget request: {target_query}\n\nStored items:\n0. NONE\n" + "\n".join(lines) + "\n\nExact number:"},
            ],
            max_new_tokens=8,
        )
        m = re.search(r"\b(\d+)\b", raw)
        if m:
            pick = int(m.group(1))
            if 1 <= pick <= len(cands):
                return cands[pick - 1][0], cands[pick - 1][1]
        return None, None

    def forget_memory(self, target_query):
        """True weight-level selective unlearning for any Fact or Python Skill."""
        kind, target = self._find_target_to_forget(target_query)
        if target is None:
            return False, f"No stored fact or skill matched `{target_query}`."

        entries = self.facts if kind == "fact" else self.skills
        label = target["topic"] if kind == "fact" else target["name"]
        owner_mode, owner_idx = target["owner"]
        self.unlearning_events = getattr(self, "unlearning_events", 0) + 1

        # Case 1: Episodic slot -> physically excise slot & reclaim parameters
        if owner_mode == "episodic":
            entries.remove(target)
            for l in self.lora_layers:
                l.remove_slot("episodic", owner_idx)
            for e in self.facts + self.skills:
                if e["owner"][0] == "episodic" and e["owner"][1] > owner_idx:
                    e["owner"] = ("episodic", e["owner"][1] - 1)
            self.history = []
            self.controller.mode = "base"
            self.controller.active_idx = -1
            self._auto_checkpoint(f"unlearn:{label}")
            return True, (
                f"UNLEARNED {kind.upper()} `{label}` -> Physically excised Episodic Slot #{owner_idx} "
                f"(reclaimed {self.per_ep_params:,} params, chat buffer scrubbed)"
            )

        # Case 2: Cortical Lobe -> either prune empty lobe OR scrub weights & self-replay surviving siblings
        siblings = [e for e in entries if e["owner"] == (owner_mode, owner_idx) and e is not target]

        if not siblings:
            entries.remove(target)
            for l in self.lora_layers:
                l.remove_slot(owner_mode, owner_idx)
            for e in entries:
                if e["owner"][0] == owner_mode and e["owner"][1] > owner_idx:
                    e["owner"] = (owner_mode, e["owner"][1] - 1)
            self.history = []
            self.controller.mode = "base"
            self.controller.active_idx = -1
            reclaimed = self.per_fact_params if owner_mode == "fact" else self.per_code_params
            self._auto_checkpoint(f"unlearn:{label}")
            return True, (
                f"UNLEARNED {kind.upper()} `{label}` -> Pruned sole-resident {owner_mode.upper()} LOBE #{owner_idx} "
                f"(reclaimed {reclaimed:,} params, chat buffer scrubbed)"
            )

        # Capture Teacher Self-Replay ONLY for surviving siblings before wiping the lobe weights
        if kind == "fact":
            replay_map = {s["topic"]: self.recall_fact_from_weights(s) for s in siblings}
        else:
            replay_map = {s["name"]: self._recall_verified_skill_code(s) for s in siblings}

        entries.remove(target)
        for l in self.lora_layers:
            l.reset_slot(owner_mode, owner_idx)

        pairs = []
        for s in siblings:
            if kind == "fact":
                pairs.extend(self._build_fact_pairs(s["topic"], s["question"], replay_map[s["topic"]]))
            else:
                pairs.extend(self._build_skill_pairs(s["name"], replay_map[s["name"]]))

        def _verify_survivors(m, i):
            ok = 0
            for s in siblings:
                if kind == "fact":
                    r = self.recall_fact_from_weights(s, None, (m, i))
                    if _keywords_present(r, s["verify_keywords"]):
                        ok += 1
                else:
                    c = self.recall_skill_from_weights(s, f"Write the Python function {s['name']}.", (m, i))
                    if verify_io_cases(c, s["name"], s["train_cases"], helper_codes=self._resolve_skill_helpers(s))[0] == len(s["train_cases"]):
                        ok += 1
            return ok, len(siblings)

        eps, loss, vh, vt = self._train_slot(
            owner_mode, owner_idx, pairs,
            epochs=self.mitosis_child_epochs, lr=self.lr_lobe, verify_fn=_verify_survivors,
        )
        for l in self.lora_layers:
            l.freeze_slot(owner_mode, owner_idx)

        # Direct weight-level erasure audit on the scrubbed lobe
        if kind == "fact":
            probe = self.recall_fact_from_weights(target, None, (owner_mode, owner_idx))
            scrub_status = "ERASED" if not _keywords_present(probe, target["verify_keywords"]) else "RESIDUAL"
        else:
            scrub_status = "SCRUBBED"

        self.history = []
        self.controller.mode = "base"
        self.controller.active_idx = -1
        self._auto_checkpoint(f"unlearn:{label}")
        return True, (
            f"WEIGHT-LEVEL UNLEARNING `{label}` inside {owner_mode.upper()} LOBE #{owner_idx} "
            f"(lobe-probe={scrub_status} | {len(siblings)} sibling(s) preserved via self-replay: {vh}/{vt} in {eps} eps, "
            f"chat buffer scrubbed)"
        )

    # ==========================================================================
    # PROCEDURAL LEARNING (PARALLEL WAKE SELF-PLAY + GENERALIZATION GATE)
    # ==========================================================================
    def _select_composable_helpers(self, spec, func_name, top_k=6):
        """Retrieve relevant existing skills that a new skill can call as building blocks."""
        cands = [s for s in self.skills if s["name"] != func_name]
        if not cands:
            return []
        q_emb = self.router.embed_intent(f"{func_name}: {spec}")
        spec_lo = (spec or "").lower()
        scored = []
        for s in cands:
            sim = self.router._top_k_sim(q_emb, s["intent_bank"], k=3)
            if s["name"].lower() in spec_lo:
                sim = max(sim, 0.99)
            scored.append((s, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        picked = [s for s, sim in scored[:top_k] if sim >= 0.18]
        return picked or [s for s, _ in scored[:min(4, len(scored))]]

    def _resolve_skill_helpers(self, skill_or_deps, _seen=None):
        """Recursively recall helper skill code from Code Lobes in bottom-up dependency order."""
        if _seen is None:
            _seen = set()
        if isinstance(skill_or_deps, dict):
            deps = list(skill_or_deps.get("deps") or [])
            if skill_or_deps.get("name"):
                _seen.add(skill_or_deps["name"])
        else:
            deps = list(skill_or_deps or [])
        if not deps:
            return []

        by_name = {s["name"]: s for s in self.skills}
        tmap = getattr(self, "_active_teacher_map", None) or {}
        saved_mode = self.controller.mode
        saved_idx = self.controller.active_idx
        ordered_codes = []
        try:
            for dep_name in deps:
                if dep_name in _seen:
                    continue
                dep_entry = by_name.get(dep_name)
                if dep_entry is None:
                    continue
                _seen.add(dep_name)
                ordered_codes.extend(self._resolve_skill_helpers(dep_entry, _seen=_seen))
                if dep_name in tmap:
                    code = tmap[dep_name]
                else:
                    code = self.recall_skill_from_weights(dep_entry)
                    if not code:
                        code = self.recall_skill_from_weights(dep_entry, phrasing=f"Implement {dep_name} in Python.")
                if code:
                    ordered_codes.append(code)
        finally:
            self.controller.mode = saved_mode
            self.controller.active_idx = saved_idx
        return ordered_codes

    def learn_skill(self, func_name, signature, spec, train_cases, retry_rounds=3):
        last_err, solved_code, tries_used = None, None, 0
        solved_deps, solved_helper_codes = [], []
        temps = (0.55, 0.72, 0.88)

        helper_entries = self._select_composable_helpers(spec, func_name, top_k=6)
        all_skill_names = [s["name"] for s in self.skills if s["name"] != func_name]
        helper_block = ""
        if helper_entries:
            h_lines = [f"- `{h['sig']}` — {h['spec']}" for h in helper_entries]
            helper_block = (
                "\nAvailable verified helper skills already in scope (call them directly by name when helpful; do NOT redefine them):\n"
                + "\n".join(h_lines)
            )

        for r_idx in range(1 + retry_rounds):
            is_greedy = (r_idx == 0)
            k = 1 if is_greedy else self.wake_batch_k
            msg = (
                f"Write a concise, bug-free Python function with exact signature `{signature}`.\n"
                f"Specification: {spec}{helper_block}\n"
                f"Output ONLY the Python function `{func_name}` (and any needed stdlib import). Do not redefine helpers. No explanation."
            )
            if last_err and not is_greedy:
                msg += f"\nPrevious attempt failed unit test: {last_err}\nFix the bug and output ONLY the corrected function."

            chat = format_chat_prompt(
                self.tokenizer,
                [{"role": "system", "content": "You write concise, bug-free Python functions. Output code only."},
                 {"role": "user", "content": msg}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            self.controller.mode = "base"
            self.controller.active_idx = -1
            inputs = self.tokenizer(chat, return_tensors="pt").to(self.input_device)
            p_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs, max_new_tokens=220, do_sample=(not is_greedy), num_return_sequences=k,
                    temperature=(None if is_greedy else temps[min(r_idx - 1, len(temps) - 1)]),
                    top_p=(None if is_greedy else 0.92),
                    eos_token_id=self.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
                )

            round_err = None
            for j in range(out_ids.shape[0]):
                tries_used += 1
                raw = strip_thinking_blocks(self.tokenizer.decode(out_ids[j][p_len:], skip_special_tokens=True))
                cand = extract_python_module(raw, func_name)
                cand_deps = find_called_helpers(cand, all_skill_names, self_name=func_name)
                cand_hcodes = self._resolve_skill_helpers(cand_deps)
                p, t, err = verify_io_cases(cand, func_name, train_cases, helper_codes=cand_hcodes)
                if p == t:
                    solved_code = cand
                    solved_deps = cand_deps
                    solved_helper_codes = cand_hcodes
                    break
                if round_err is None:
                    round_err = err
            if solved_code:
                break
            last_err = round_err

        if not solved_code:
            return False, f"Could not verify `{func_name}` in {tries_used} attempts ({last_err})."

        if solved_deps:
            print(f"  [RECURSIVE SKILL] `{func_name}` composes Code Lobe helper(s): {solved_deps}", flush=True)

        intent_bank, intent_vec, tau = self.router.dream_intent_bank(func_name, spec, kind="code", n_dreams=6)
        for l in self.lora_layers:
            l.add_slot("episodic")
        ep_idx = self.lora_layers[0].count_slots("episodic") - 1

        entry = {
            "name": func_name, "sig": signature, "spec": spec, "train_cases": train_cases,
            "deps": solved_deps,
            "intent_bank": intent_bank, "intent_vec": intent_vec, "tau": tau,
            "owner": ("episodic", ep_idx),
        }
        pairs = self._build_skill_pairs(func_name, solved_code)

        def _verify_skill(m, i):
            c1 = self.recall_skill_from_weights(entry, f"Write the Python function {func_name}.", (m, i))
            c2 = self.recall_skill_from_weights(entry, f"Output the Python function {func_name}.", (m, i))
            ok1 = verify_io_cases(c1, func_name, train_cases, helper_codes=solved_helper_codes)[0] == len(train_cases)
            ok2 = verify_io_cases(c2, func_name, train_cases, helper_codes=solved_helper_codes)[0] == len(train_cases)
            return int(ok1 and ok2), 1

        eps, loss, vh, vt = self._train_slot("episodic", ep_idx, pairs, epochs=30, lr=self.lr_episodic, verify_fn=_verify_skill)
        for l in self.lora_layers:
            l.freeze_slot("episodic", ep_idx)
        self.skills.append(entry)
        return True, f"LEARNED SKILL `{func_name}` (try {tries_used}) -> Episodic #{ep_idx} ({eps} eps, loss={loss:.3f}, gen-gate={vh}/{vt}, tau={tau:.2f})"

    # ==========================================================================
    # UNIFIED DUAL-DOMAIN DEEP SLEEP (FACT LOBES + CODE LOBES + MITOSIS)
    # ==========================================================================
    def _split_2means(self, entries):
        n = len(entries)
        C = torch.stack([e["intent_vec"] for e in entries], dim=0)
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
        return [entries[i] for i in order[:mid]], [entries[i] for i in order[mid:]]

    def _consolidate_domain_lobe(self, domain, lobe_idx, group, teacher_map, budget_epochs):
        train_pairs = []
        for e in group:
            if domain == "fact":
                train_pairs.extend(self._build_fact_pairs(e["topic"], e["question"], teacher_map[e["topic"]]))
            else:
                train_pairs.extend(self._build_skill_pairs(e["name"], teacher_map[e["name"]]))

        for l in self.lora_layers:
            l.reset_slot(domain, lobe_idx)

        def _verify_group(m, i):
            bs = 8 if self.device == "cuda" else 2
            if domain == "fact":
                p1 = [f"Memory Query: {e['question']}\nMemory Recall:" for e in group]
                r1_list = self._batch_recall_facts(group, p1, (m, i), batch_size=bs)
                pass1 = [idx for idx, (e, r1) in enumerate(zip(group, r1_list)) if _keywords_present(r1, e["verify_keywords"])]
                if len(pass1) < len(group):
                    return len(pass1), len(group)
                p2 = [f"Provide the saved memory for: {e['question']}\nMemory Recall:" for e in group]
                r2_list = self._batch_recall_facts(group, p2, (m, i), batch_size=bs)
                passed = sum(1 for e, r2 in zip(group, r2_list) if _keywords_present(r2, e["verify_keywords"]))
                return passed, len(group)
            else:
                h_map = {e["name"]: self._resolve_skill_helpers(e) for e in group}
                p1 = [f"Task: Write the Python function {e['name']}.\nCode:\n" for e in group]
                c1_list = self._batch_recall_skills(group, p1, (m, i), batch_size=bs)
                pass1 = [
                    idx for idx, (e, c1) in enumerate(zip(group, c1_list))
                    if verify_io_cases(c1, e["name"], e["train_cases"], helper_codes=h_map[e["name"]])[0] == len(e["train_cases"])
                ]
                if len(pass1) < len(group):
                    return len(pass1), len(group)
                p2 = [f"Task: Output the Python function {e['name']}.\nCode:\n" for e in group]
                c2_list = self._batch_recall_skills(group, p2, (m, i), batch_size=bs)
                passed = sum(
                    1 for e, c2 in zip(group, c2_list)
                    if verify_io_cases(c2, e["name"], e["train_cases"], helper_codes=h_map[e["name"]])[0] == len(e["train_cases"])
                )
                return passed, len(group)

        eff_budget = self.mitosis_child_epochs if len(group) == 1 else budget_epochs
        eps, loss, vh, vt = self._train_slot(domain, lobe_idx, train_pairs, epochs=eff_budget, lr=self.lr_lobe, verify_fn=_verify_group)

        if vh == vt or len(group) <= 1:
            for l in self.lora_layers:
                l.freeze_slot(domain, lobe_idx)
            for e in group:
                e["owner"] = (domain, lobe_idx)
            labels = [e["topic"] if domain == "fact" else e["name"] for e in group]
            print(f"  [{domain.upper()} LOBE #{lobe_idx} OK] Absorbed {len(group)} items {labels} ({eps}/{eff_budget} eps, loss={loss:.3f}, gen-gate={vh}/{vt})", flush=True)
            return

        self.mitosis_events[domain] += 1
        left, right = self._split_2means(group)
        for l in self.lora_layers:
            l.add_slot(domain)
        child_b = self.lora_layers[0].count_slots(domain) - 1
        print(
            f"  >>> [{domain.upper()} MITOSIS #{self.mitosis_events[domain]}] Lobe #{lobe_idx} saturated (gen-gate={vh}/{vt}) -> "
            f"Split into Lobe #{lobe_idx} ({len(left)}) + NEW Lobe #{child_b} ({len(right)})",
            flush=True,
        )
        self._consolidate_domain_lobe(domain, lobe_idx, left, teacher_map, self.mitosis_child_epochs)
        self._consolidate_domain_lobe(domain, child_b, right, teacher_map, self.mitosis_child_epochs)

    def solve_and_learn_recursive(
        self, func_name, signature, spec, train_cases=None, force_decompose=False, max_helpers=2
    ):
        """Autonomous recursive skill builder:
        1. Attempts direct skill synthesis (reusing existing Code Lobe helpers).
        2. On failure (or when force_decompose=True), diagnoses missing primitive helper(s),
           learns & sandbox-verifies each helper into weights, then re-synthesizes the parent skill.
        """
        cases = list(train_cases or [])
        if not cases:
            gen_ex = _parse_json_block(self._chat_base(
                [
                    {"role": "system", "content": 'Output JSON {"examples": [{"args": [...], "out": ...}]} with 3 small exact test cases matching the positional arguments.'},
                    {"role": "user", "content": f"Signature: {signature}\nSpec: {spec}\nJSON:"},
                ],
                max_new_tokens=180,
            ))
            for ex in (gen_ex or {}).get("examples", []):
                if isinstance(ex, dict) and "args" in ex and "out" in ex:
                    cases.append((tuple(_normalize_call_args(signature, ex["args"])), ex["out"]))
        if not cases:
            return False, f"Could not generate verification test cases for `{func_name}`.", {"helpers_learned": []}

        # Fast path: try direct synthesis first unless explicitly requesting decomposition
        if not force_decompose:
            ok, ev = self.learn_skill(func_name, signature, spec, cases, retry_rounds=1)
            if ok:
                sk = next((s for s in self.skills if s["name"] == func_name), None)
                return True, ev, {
                    "decomposed": False,
                    "helpers_learned": [],
                    "deps": list((sk or {}).get("deps") or []),
                }

        # Decomposition stage: ask frozen backbone to propose missing primitive sub-skill(s)
        existing_names = {s["name"] for s in self.skills}
        existing_str = ", ".join(sorted(existing_names)[:24]) or "(none)"
        plan_raw = self._chat_base(
            [
                {
                    "role": "system",
                    "content": (
                        "You are an autonomous software architect decomposing a Python problem into 1 or 2 "
                        "small, reusable primitive helper functions. Output strict JSON ONLY:\n"
                        '{"helpers": [{"name": "snake_case_name", "signature": "def snake_case_name(x):", '
                        '"spec": "concise 1-sentence spec", "examples": [{"args": [...], "out": ...}, {"args": [...], "out": ...}]}]}'
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Target function: `{signature}`\n"
                        f"Target spec: {spec}\n"
                        f"Already learned skills (do not duplicate): {existing_str}\n"
                        f"Propose 1-{max_helpers} clean missing primitive helper(s) that `{func_name}` should call. JSON:"
                    ),
                },
            ],
            max_new_tokens=360,
        )
        plan = _parse_json_block(plan_raw) or {}
        proposed = plan.get("helpers") or []
        helpers_learned = []
        helper_logs = []

        for h in proposed[:max_helpers]:
            if not isinstance(h, dict):
                continue
            h_name = re.sub(r"[^a-zA-Z0-9_]", "_", str(h.get("name") or "")).strip("_")
            if not h_name or h_name == func_name or h_name in existing_names:
                continue
            h_sig = str(h.get("signature") or f"def {h_name}(x):").strip()
            h_spec = str(h.get("spec") or f"Helper function {h_name}").strip()
            h_cases = []
            for ex in (h.get("examples") or []):
                if isinstance(ex, dict) and "args" in ex and "out" in ex:
                    h_cases.append((tuple(_normalize_call_args(h_sig, ex["args"])), ex["out"]))
            if not h_cases:
                continue
            print(f"  [AUTO-DECOMPOSE] Synthesizing missing primitive `{h_name}`...", flush=True)
            h_ok, h_ev = self.learn_skill(h_name, h_sig, h_spec, h_cases, retry_rounds=2)
            helper_logs.append(h_ev)
            if h_ok:
                helpers_learned.append(h_name)
                existing_names.add(h_name)

        # Retry parent synthesis with newly invented helper(s) explicitly surfaced in spec
        aug_spec = spec
        if helpers_learned:
            aug_spec = f"{spec} Call the newly learned helper(s): {', '.join(helpers_learned)}."

        ok, ev = self.learn_skill(func_name, signature, aug_spec, cases, retry_rounds=3)
        sk = next((s for s in self.skills if s["name"] == func_name), None)
        return ok, ev, {
            "decomposed": True,
            "helpers_learned": helpers_learned,
            "helper_logs": helper_logs,
            "deps": list((sk or {}).get("deps") or []),
        }

    def deep_sleep(self, label="UNIFIED DEEP SLEEP"):
        c_pre = self.counts()
        if c_pre["episodic"] == 0:
            return "No new episodic memories to consolidate."
        print(f"\n=== {label}: Compressing {c_pre['episodic']} Episodic Slot(s) ({c_pre['facts']} facts, {c_pre['skills']} skills) ===", flush=True)

        for domain, entries in (("fact", self.facts), ("code", self.skills)):
            new_ep = [e for e in entries if e["owner"][0] == "episodic"]
            if not new_ep:
                continue
            teacher_map = {}
            for e in entries:
                if domain == "fact":
                    teacher_map[e["topic"]] = self.recall_fact_from_weights(e)
                else:
                    teacher_map[e["name"]] = self._recall_verified_skill_code(e)

            n_lobes = self.lora_layers[0].count_slots(domain)
            if n_lobes == 0:
                for l in self.lora_layers:
                    l.add_slot(domain)
                groups = {0: list(entries)}
                touched = [0]
            else:
                groups = {i: [e for e in entries if e["owner"] == (domain, i)] for i in range(n_lobes)}
                touched_set = set()
                for e in new_ep:
                    best_l, best_sim = 0, -2.0
                    for l_idx, grp in groups.items():
                        if not grp:
                            continue
                        cent = F.normalize(torch.stack([g["intent_vec"] for g in grp], dim=0).mean(dim=0), dim=0)
                        sim = float(torch.dot(e["intent_vec"], cent).item())
                        if sim > best_sim:
                            best_sim, best_l = sim, l_idx
                    groups[best_l].append(e)
                    touched_set.add(best_l)
                touched = sorted(touched_set)

            self._active_teacher_map = teacher_map if domain == "code" else None
            try:
                for l_idx in touched:
                    self._consolidate_domain_lobe(domain, l_idx, groups[l_idx], teacher_map, self.sleep_budget_epochs)
            finally:
                self._active_teacher_map = None

        for l in self.lora_layers:
            l.clear_bank("episodic")

        c_post = self.counts()
        linear_p = (c_post["facts"] + c_post["skills"]) * self.per_ep_params
        post_p = self.total_lora_params()
        msg = (
            f"Deep Sleep pruned {c_pre['episodic']} Rank-{self.episodic_rank} episodic slot(s) -> "
            f"{c_post['fact_lobes']} Fact Lobe(s) + {c_post['code_lobes']} Code Lobe(s) "
            f"({post_p:,} params vs {linear_p:,} linear -> {linear_p / max(1, post_p):.1f}x compression!)"
        )
        print(f"  [SLEEP DONE] {msg}", flush=True)
        self._auto_checkpoint(label)
        print("", flush=True)
        return msg

    # ==========================================================================
    # PUNCTUATION-FREE, CONTEXT-AWARE 2-STEP INTENT GATE + NATURAL CHAT LOOP
    # ==========================================================================
    def _llm_stage1_gate(self, user_msg):
        last_turn = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in self.history[-2:]
        )
        gate_sys = (
            "Classify the user's LATEST message into EXACTLY ONE label:\n"
            "- TEACH_FACT : User shares ANY personal fact, name, identity, preference, like/dislike, "
            "detail, OR answers a personal question the assistant just asked.\n"
            "- CORRECT_FACT : User explicitly updates, renames, or reverses a previously stated personal fact.\n"
            "- TEACH_SKILL : User explicitly defines or teaches a new Python function/skill.\n"
            "- FORGET_MEMORY : User explicitly asks YOU to forget, erase, delete, or unlearn a stored personal fact or Python skill.\n"
            "- CHAT : User is asking ANY question (even without a question mark), asking to compute something, "
            "or making generic non-personal chatter.\n\n"
            "Examples:\n"
            "Prev: ASSISTANT: Could you please tell me your name? | Latest: zodak -> TEACH_FACT\n"
            "Prev: (none) | Latest: i love food -> TEACH_FACT\n"
            "Prev: (none) | Latest: actually i hate pizza now -> CORRECT_FACT\n"
            "Prev: (none) | Latest: forget my backup drone callsign -> FORGET_MEMORY\n"
            "Prev: (none) | Latest: delete the c_to_f skill -> FORGET_MEMORY\n"
            "Prev: (none) | Latest: i forgot my keys at home -> CHAT\n"
            "Prev: (none) | Latest: whats my name -> CHAT\n"
            "Prev: (none) | Latest: hello how are you -> CHAT\n"
            "Output ONLY the single label."
        )
        gate_raw = self._chat_base(
            [
                {"role": "system", "content": gate_sys},
                {
                    "role": "user",
                    "content": (
                        f"Previous exchange:\n{last_turn or '(none)'}\n\n"
                        f"Latest user message: {user_msg}\nLabel:"
                    ),
                },
            ],
            max_new_tokens=10,
        ).upper()
        for lbl in ("FORGET_MEMORY", "TEACH_SKILL", "CORRECT_FACT", "TEACH_FACT"):
            if lbl in gate_raw:
                return lbl
        return "CHAT"

    def _analyze_turn(self, user_msg, force_llm_gate=False):
        known_topics = [f["topic"] for f in self.facts]
        known_skills = [s["name"] for s in self.skills]

        t0 = time.perf_counter()
        if not force_llm_gate and getattr(self, "intent_gate", None) is not None:
            pred, conf, margin, g_ms, detail = self.intent_gate.predict(user_msg, self.history)
            if pred != "ESCALATE":
                intent = pred
                gate_meta = f"NEURAL({intent}, p={conf:.2f}, {g_ms:.0f}ms)"
            else:
                intent = self._llm_stage1_gate(user_msg)
                tot_ms = (time.perf_counter() - t0) * 1000.0
                gate_meta = f"LLM_FALLBACK({intent}, {detail}, {tot_ms:.0f}ms)"
        else:
            intent = self._llm_stage1_gate(user_msg)
            tot_ms = (time.perf_counter() - t0) * 1000.0
            gate_meta = f"LLM_FORCED({intent}, {tot_ms:.0f}ms)"

        if intent == "CHAT":
            return {"action": "CHAT", "_gate": gate_meta}
        if intent == "FORGET_MEMORY":
            return {"action": "FORGET_MEMORY", "target": user_msg, "_gate": gate_meta}

        recent = self.history[-4:]
        hist_str = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent) or "(start)"
        if intent in ("TEACH_FACT", "CORRECT_FACT"):
            topic_rule = (
                "Reuse the matching existing topic from Known memory topics."
                if intent == "CORRECT_FACT"
                else "Invent a distinct new snake_case topic name (e.g. user_name, food_preference)."
            )
            ext_sys = (
                f"Extract a {intent} JSON object from the user's LATEST message (using Recent dialogue if they are answering the assistant's question).\n"
                f"Format: {{\"action\": \"{intent}\", \"topic\": \"snake_case_topic\", "
                "\"question\": \"concise self-contained question (e.g. 'What is my name?' or 'Do I like food?')\", "
                "\"answer\": \"complete factual answer using the user's exact words/names/dates/preferences\", "
                "\"keywords\": [\"exact_substring1\"]}\n"
                f"{topic_rule}\nOutput ONLY valid JSON."
            )
        else:
            ext_sys = (
                "Extract a TEACH_SKILL JSON object from the user's message.\n"
                "Format: {\"action\": \"TEACH_SKILL\", \"name\": \"snake_case_func\", \"signature\": \"def func(args):\", "
                "\"spec\": \"exact algorithmic spec\", \"examples\": [{\"args\": [...], \"out\": ...}]}\n"
                "IMPORTANT: `args` is the list of positional arguments matching the signature: "
                "scalar `def f(r):` with r=1 -> {\"args\": [1], \"out\": 4.19}; "
                "list `def f(nums):` with [2,3,4] -> {\"args\": [[2,3,4]], \"out\": 12}.\n"
                "Output ONLY valid JSON."
            )

        raw = self._chat_base(
            [
                {"role": "system", "content": ext_sys},
                {
                    "role": "user",
                    "content": (
                        f"Known memory topics: {known_topics}\n"
                        f"Known skills: {known_skills}\n"
                        f"Recent dialogue:\n{hist_str}\n\n"
                        f"Latest user message: {user_msg}\nJSON:"
                    ),
                },
            ],
            max_new_tokens=260,
        )
        parsed = _parse_json_block(raw)
        if not isinstance(parsed, dict):
            return {"action": "CHAT", "_gate": gate_meta}
        parsed["action"] = intent
        parsed["_gate"] = gate_meta
        if intent in ("TEACH_FACT", "CORRECT_FACT") and not _is_grounded_in_message(str(parsed.get("answer", "")), user_msg):
            return {"action": "CHAT", "_gate": gate_meta}
        return parsed

    def _extract_skill_args(self, user_msg, skill_entry):
        raw = self._chat_base(
            [
                {
                    "role": "system",
                    "content": (
                        "Extract exact positional arguments for a Python function call as JSON "
                        "{\"run\": true, \"args\": [...]} or {\"run\": false} if no concrete input values are present.\n"
                        "Examples:\n"
                        "- Function `def sphere_volume(r):` with 'radius 5' -> {\"run\": true, \"args\": [5]}\n"
                        "- Function `def glint(nums):` with '[4, 7, 10]' -> {\"run\": true, \"args\": [[4, 7, 10]]}\n"
                        "Output ONLY valid JSON."
                    ),
                },
                {"role": "user", "content": f"Function: {skill_entry['sig']}\nSpec: {skill_entry['spec']}\nUser message: {user_msg}\nJSON:"},
            ],
            max_new_tokens=100,
        )
        parsed = _parse_json_block(raw)
        if isinstance(parsed, dict) and parsed.get("run") and "args" in parsed:
            return _normalize_call_args(skill_entry["sig"], parsed["args"], train_cases=skill_entry.get("train_cases"))
        return None

    def chat(self, user_msg):
        stripped = (user_msg or "").strip()
        if stripped.lower().startswith("/forget "):
            target = stripped[8:].strip()
            ok, ev = self.forget_memory(target)
            trace = {"action": "FORGET_MEMORY", "events": [ev], "route": "UNLEARN" if ok else "BASE"}
            reply = (
                "Done — I have permanently scrubbed that from my weights and cleared short-term context."
                if ok else ev
            )
            return reply, trace

        parsed = self._analyze_turn(user_msg)
        action = parsed["action"]
        trace = {"action": action, "events": [], "route": "BASE", "gate": parsed.get("_gate", "N/A")}

        if action == "FORGET_MEMORY":
            ok, ev = self.forget_memory(parsed.get("target") or user_msg)
            trace["events"].append(ev)
            trace["route"] = "UNLEARN" if ok else "BASE"
            reply = (
                "Done — I've permanently erased that from my memory weights."
                if ok else f"I couldn't find a matching stored memory to erase ({ev})."
            )
            return reply, trace

        if action in ("TEACH_FACT", "CORRECT_FACT") and parsed.get("question") and parsed.get("answer"):
            topic = re.sub(r"[^a-zA-Z0-9_]", "_", str(parsed.get("topic", "memory")).lower()).strip("_") or "memory"
            if getattr(self, "background_writes", False):
                self._ensure_bg_state()
                q_txt, a_txt, kws = parsed["question"], parsed["answer"], parsed.get("keywords", [])
                is_corr = (action == "CORRECT_FACT")
                self._staging_facts[topic] = {"topic": topic, "question": q_txt, "answer": a_txt, "keywords": kws}

                def _bg_commit():
                    with self._bg_lock:
                        try:
                            self.learn_or_reconsolidate_fact(topic, q_txt, a_txt, kws, user_msg=user_msg, is_correction=is_corr)
                        finally:
                            self._staging_facts.pop(topic, None)

                t = threading.Thread(target=_bg_commit, daemon=True)
                self._bg_threads.append(t)
                t.start()
                trace["events"].append(f"STAGED `{topic}` -> background Rank-8 LoRA training queued")
                trace["route"] = "EPISODIC/ASYNC"
                reply = f"Got it — staged `{topic}` immediately and committing it to weights in the background."
            else:
                ev = self.learn_or_reconsolidate_fact(
                    topic, parsed["question"], parsed["answer"], parsed.get("keywords", []),
                    user_msg=user_msg, is_correction=(action == "CORRECT_FACT"),
                )
                trace["events"].append(ev)
                trace["route"] = "EPISODIC/RECON"
                sys_note = f"You just committed this update directly into your memory: {ev}. Acknowledge briefly in 1 sentence."
                reply = self._synthesize_reply(user_msg, sys_note)

        elif action == "TEACH_SKILL" and parsed.get("name") and parsed.get("spec"):
            fname = re.sub(r"[^a-zA-Z0-9_]", "_", str(parsed["name"])).strip("_")
            sig = parsed.get("signature") or f"def {fname}(x):"
            ex_raw = parsed.get("examples") or []
            cases = []
            for ex in ex_raw:
                if isinstance(ex, dict) and "args" in ex and "out" in ex:
                    norm_args = _normalize_call_args(sig, ex["args"])
                    cases.append((tuple(norm_args), ex["out"]))
            if not cases:
                gen_ex = _parse_json_block(self._chat_base(
                    [{"role": "system", "content": "Output JSON {\"examples\": [{\"args\": [...], \"out\": ...}]} with 3 small exact test cases matching the positional arguments."},
                     {"role": "user", "content": f"Signature: {sig}\nSpec: {parsed['spec']}\nJSON:"}],
                    max_new_tokens=160,
                ))
                for ex in (gen_ex or {}).get("examples", []):
                    if isinstance(ex, dict) and "args" in ex and "out" in ex:
                        norm_args = _normalize_call_args(sig, ex["args"])
                        cases.append((tuple(norm_args), ex["out"]))

            ok, ev = self.learn_skill(fname, sig, parsed["spec"], cases)
            trace["events"].append(ev)
            trace["route"] = "EPISODIC/CODE" if ok else "BASE"
            sys_note = (
                f"You just {'learned and verified' if ok else 'could not verify'} the Python skill `{fname}`. "
                "Confirm naturally in 1 short sentence without echoing internal logs or code."
            )
            reply = self._synthesize_reply(user_msg, sys_note)

        else:
            context_notes = []
            recalled_lines = []
            picked_facts = []

            # Stage A0: Check any in-flight background-staged facts (instant read-your-writes)
            staging = getattr(self, "_staging_facts", None) or {}
            if staging:
                low_q = user_msg.lower()
                for st_topic, st_item in list(staging.items()):
                    toks = [w for w in re.findall(r"[a-z0-9_]{3,}", f"{st_topic} {st_item['question']}".lower()) if w not in ("what", "does", "the", "that", "this", "your")]
                    if any(tok in low_q for tok in toks):
                        recalled_lines.append(f"- ({st_topic} [staging]): {st_item['answer']}")
                        trace["events"].append(f"STAGING HIT `{st_topic}` -> {st_item['answer']!r}")
                        trace["route"] = f"FACT:{st_topic}@STAGING"

            # Stage A: Retrieve & recall relevant Fact Lobes first (enables FACT -> CODE composition)
            fact_cands, _, _ = self.router.retrieve_candidates(user_msg, self.facts, top_k=3)
            picked_facts = self._rerank_facts(user_msg, fact_cands)
            if picked_facts:
                for f_entry, sc, tau in picked_facts:
                    recalled = self.recall_fact_from_weights(f_entry)
                    trace["events"].append(
                        f"FACT RERANK HIT `{f_entry['topic']}`@{f_entry['owner'][0].upper()}#{f_entry['owner'][1]} (sc={sc:.2f}) -> \"{recalled}\""
                    )
                    recalled_lines.append(f"- ({f_entry['topic']}): {recalled}")
                top_f = picked_facts[0][0]
                trace["route"] = f"FACT:{top_f['topic']}@{top_f['owner'][0].upper()}#{top_f['owner'][1]}"

            # Stage B: Retrieve Skill Lobes (with cross-lobe argument grounding from recalled facts)
            skill_cands, _, _ = self.router.retrieve_candidates(user_msg, self.skills, top_k=3)
            if not skill_cands and self.skills:
                q_emb = self.router.embed_intent(user_msg)
                scored = sorted(
                    [(s, self.router._top_k_sim(q_emb, s["intent_bank"], k=3), s["tau"]) for s in self.skills],
                    key=lambda x: x[1], reverse=True,
                )
                skill_cands = [x for x in scored[:3] if x[1] >= 0.25]
            picked_skill = self._rerank_skill(user_msg, skill_cands)
            if picked_skill is not None:
                sk, sc, tau = picked_skill
                cand_names = [f"{c[0]['name']}({c[1]:.2f})" for c in skill_cands]
                composed_from_facts = False
                if recalled_lines:
                    augmented = (
                        f"{user_msg}\n\nKnown facts (use these exact values over general knowledge):\n"
                        + "\n".join(recalled_lines)
                    )
                    call_args = self._extract_skill_args(augmented, sk)
                    if call_args is not None:
                        composed_from_facts = True
                    else:
                        call_args = self._extract_skill_args(user_msg, sk)
                else:
                    call_args = self._extract_skill_args(user_msg, sk)

                # Fallback bridge if Stage A missed a relevant fact and no literal args were found
                if call_args is None and self.facts and not picked_facts:
                    q_emb = self.router.embed_intent(user_msg)
                    scored_f = sorted(
                        [(f, self.router._top_k_sim(q_emb, f["intent_bank"], k=3), f["tau"]) for f in self.facts],
                        key=lambda x: x[1], reverse=True,
                    )
                    picked_facts = self._rerank_facts(user_msg, scored_f[:5])
                    for f_entry, fsc, _ in picked_facts:
                        recalled = self.recall_fact_from_weights(f_entry)
                        trace["events"].append(
                            f"FACT BRIDGE HIT `{f_entry['topic']}`@{f_entry['owner'][0].upper()}#{f_entry['owner'][1]} (sc={fsc:.2f}) -> \"{recalled}\""
                        )
                        recalled_lines.append(f"- ({f_entry['topic']}): {recalled}")
                    if recalled_lines:
                        augmented = (
                            f"{user_msg}\n\nKnown facts (use these exact values over general knowledge):\n"
                            + "\n".join(recalled_lines)
                        )
                        call_args = self._extract_skill_args(augmented, sk)
                        if call_args is not None:
                            composed_from_facts = True

                if call_args is not None:
                    code = self.recall_skill_from_weights(sk)
                    all_sk_names = [s["name"] for s in self.skills if s["name"] != sk["name"]]
                    sk_deps = list(dict.fromkeys(
                        list(sk.get("deps") or []) + find_called_helpers(code, all_sk_names, self_name=sk["name"])
                    ))
                    h_codes = self._resolve_skill_helpers(sk_deps) if sk_deps else []
                    ok, result = execute_skill_call(code, sk["name"], call_args, helper_codes=h_codes)
                    if not ok:
                        code = self.recall_skill_from_weights(sk, phrasing=f"Implement {sk['name']} in Python.")
                        sk_deps = list(dict.fromkeys(
                            list(sk.get("deps") or []) + find_called_helpers(code, all_sk_names, self_name=sk["name"])
                        ))
                        h_codes = self._resolve_skill_helpers(sk_deps) if sk_deps else []
                        ok, result = execute_skill_call(code, sk["name"], call_args, helper_codes=h_codes)
                    if ok:
                        sk_tag = f"{sk['name']}@{sk['owner'][0].upper()}#{sk['owner'][1]}"
                        dep_suffix = f"[+{'+'.join(sk_deps)}]" if sk_deps else ""
                        if composed_from_facts and picked_facts:
                            top_f = picked_facts[0][0]
                            f_tag = f"{top_f['topic']}@{top_f['owner'][0].upper()}#{top_f['owner'][1]}"
                            trace["route"] = f"COMPOSE:{f_tag}->{sk_tag}{dep_suffix}"
                            trace["events"].append(
                                f"MULTI-LOBE COMPOSE {f_tag} -> `{sk['name']}{tuple(call_args)}`{dep_suffix} = {result!r}"
                            )
                        elif sk_deps:
                            trace["route"] = f"COMPOSE:CODE[{'+'.join(sk_deps)}]->{sk_tag}"
                            trace["events"].append(
                                f"RECURSIVE CODE COMPOSE deps={sk_deps} -> `{sk['name']}{tuple(call_args)}` = {result!r}"
                            )
                        else:
                            trace["route"] = f"SKILL:{sk_tag}"
                            trace["events"].append(
                                f"TOP-3 RERANK {cand_names} -> `{sk['name']}` | exec `{sk['name']}{tuple(call_args)}` = {result!r}"
                            )
                        context_notes.append(
                            f"[Verified Calculation Result]: "
                            f"Running `{sk['name']}{tuple(call_args)}` returned `{result!r}`. State this exact verified result naturally, overriding any earlier estimate or conflicting number in chat history."
                        )

            if recalled_lines:
                context_notes.append(
                    "[Known Personal Context]:\n"
                    + "\n".join(recalled_lines)
                    + "\nUse this context accurately in your natural reply."
                )

            sys_note = "\n\n".join(context_notes) if context_notes else ""
            reply = self._synthesize_reply(user_msg, sys_note)

        self.history.append({"role": "user", "content": user_msg})
        self.history.append({"role": "assistant", "content": reply})
        if len(self.history) > 16:
            self.history = self.history[-16:]

        if self.auto_sleep_threshold > 0 and self.counts()["episodic"] >= self.auto_sleep_threshold:
            trace["events"].append(self.deep_sleep("AUTO DEEP SLEEP"))

        return reply, trace

    def _synthesize_reply(self, user_msg, memory_note=""):
        sys_prompt = (
            "You are Kestrel, a grounded, concise, intelligent continual-learning AI collaborator. "
            "Answer naturally, directly, and accurately without robotic boilerplate. "
            "Speak naturally as if you simply remember this—never mention LoRA weights, neural memories, or recalled context."
        )
        if memory_note:
            sys_prompt += f"\n\n{memory_note}"
        msgs = [{"role": "system", "content": sys_prompt}] + self.history[-8:] + [{"role": "user", "content": user_msg}]
        return self._chat_base(msgs, max_new_tokens=200, do_sample=False)

    # ==========================================================================
    # COLD-BOOT PERSISTENCE + GOOGLE DRIVE AUTO-CHECKPOINTING
    # ==========================================================================
    def save_brain(self, path, quiet_prefix="SAVED"):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        c = self.counts()
        payload = {
            "version": "0.20.0",
            "model_id": self.model_id,
            "backbone": self.backbone_fingerprint,
            "load_in_4bit": self.load_in_4bit,
            "counts": c,
            "stats": {
                "reconsolidation_events": self.reconsolidation_events,
                "mitosis_events": self.mitosis_events,
                "unlearning_events": getattr(self, "unlearning_events", 0),
            },
            "router_state": self.router.state_dict(),
            "intent_gate_state": (self.intent_gate.state_dict() if getattr(self, "intent_gate", None) else None),
            "lora_state": [
                {
                    bank: {
                        "A": [a.detach().cpu() for a in l.banks[bank]["A"]],
                        "B": [b.detach().cpu() for b in l.banks[bank]["B"]],
                    }
                    for bank in ("episodic", "fact", "code")
                }
                for l in self.lora_layers
            ],
            "facts": [
                {
                    "topic": f["topic"], "question": f["question"], "verify_keywords": f["verify_keywords"],
                    "intent_bank": f["intent_bank"].detach().cpu(),
                    "intent_vec": f["intent_vec"].detach().cpu(),
                    "tau": f["tau"], "owner": f["owner"],
                }
                for f in self.facts
            ],
            "skills": [
                {
                    "name": s["name"], "sig": s["sig"], "spec": s["spec"], "train_cases": s["train_cases"],
                    "deps": list(s.get("deps") or []),
                "deps": list(s.get("deps") or []),
                    "deps": list(s.get("deps") or []),
                    "intent_bank": s["intent_bank"].detach().cpu(),
                    "intent_vec": s["intent_vec"].detach().cpu(),
                    "tau": s["tau"], "owner": s["owner"],
                }
                for s in self.skills
            ],
        }
        torch.save(payload, path)
        mb = os.path.getsize(path) / (1024 * 1024)
        print(
            f"[KestrelBrain v0.20.0 | {quiet_prefix}] -> {path} ({mb:.2f} MB | "
            f"{c['facts']} facts in {c['fact_lobes']} lobe(s), {c['skills']} skills in {c['code_lobes']} lobe(s), "
            f"{c['episodic']} episodic)",
            flush=True,
        )
        return mb

    def wipe_memory(self):
        for l in self.lora_layers:
            l.clear_all()
        self.facts, self.skills, self.history = [], [], []
        self.controller.mode = "base"
        self.controller.active_idx = -1

    def load_brain(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        saved_bb = payload.get("backbone") or {}
        saved_model = saved_bb.get("model_id") or payload.get("model_id")
        if len(payload["lora_state"]) != len(self.lora_layers):
            raise ValueError(
                f"Checkpoint backbone mismatch: '{path}' was trained on {saved_model} "
                f"({len(payload['lora_state'])} LoRA layers), but active model is {self.model_id} "
                f"({len(self.lora_layers)} LoRA layers). Use a separate .pt checkpoint per backbone."
            )
        if saved_bb and saved_bb.get("hidden_size") and saved_bb["hidden_size"] != self.backbone_fingerprint["hidden_size"]:
            raise ValueError(
                f"Checkpoint hidden_size mismatch: saved={saved_bb['hidden_size']} ({saved_model}) "
                f"vs active={self.backbone_fingerprint['hidden_size']} ({self.model_id})."
            )
        if payload["router_state"]["bg_mean"].shape != self.router.bg_mean.shape:
            raise ValueError(
                f"Checkpoint router shape mismatch: saved={tuple(payload['router_state']['bg_mean'].shape)} "
                f"vs active={tuple(self.router.bg_mean.shape)}."
            )

        self.wipe_memory()
        self.router.load_state_dict(payload["router_state"])
        if hasattr(self.router, "clear_embed_cache"):
            self.router.clear_embed_cache()
        if payload.get("intent_gate_state") and getattr(self, "intent_gate", None):
            self.intent_gate.load_state_dict(payload["intent_gate_state"])
        st_meta = payload.get("stats", {})
        if st_meta:
            self.reconsolidation_events = st_meta.get("reconsolidation_events", self.reconsolidation_events)
            self.mitosis_events = st_meta.get("mitosis_events", self.mitosis_events)
            self.unlearning_events = st_meta.get("unlearning_events", getattr(self, "unlearning_events", 0))
        for l, st in zip(self.lora_layers, payload["lora_state"]):
            dev = l.slot_device()
            for bank in ("episodic", "fact", "code"):
                n = len(st[bank]["A"])
                for i in range(n):
                    l.add_slot(bank)
                    with torch.no_grad():
                        l.banks[bank]["A"][i].copy_(st[bank]["A"][i].to(dev))
                        l.banks[bank]["B"][i].copy_(st[bank]["B"][i].to(dev))
                    l.freeze_slot(bank, i)
        for f in payload["facts"]:
            self.facts.append({
                "topic": f["topic"], "question": f["question"], "verify_keywords": f["verify_keywords"],
                "intent_bank": f["intent_bank"].to(self.device),
                "intent_vec": f["intent_vec"].to(self.device),
                "tau": f["tau"], "owner": tuple(f["owner"]),
            })
        for s in payload["skills"]:
            self.skills.append({
                "name": s["name"], "sig": s["sig"], "spec": s["spec"], "train_cases": s["train_cases"],
                "deps": list(s.get("deps") or []),
                "intent_bank": s["intent_bank"].to(self.device),
                "intent_vec": s["intent_vec"].to(self.device),
                "tau": s["tau"], "owner": tuple(s["owner"]),
            })
        c = self.counts()
        print(
            f"[KestrelBrain v0.20.0] Cold-loaded unified brain ({c['facts']} facts, {c['skills']} skills, "
            f"{c['fact_lobes']} Fact Lobe(s), {c['code_lobes']} Code Lobe(s) | {self.total_lora_params():,} params)!",
            flush=True,
        )
