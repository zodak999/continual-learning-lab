"""Kestrel v0.20.0 — Model-Agnostic & Multi-GPU Backbone Utilities.

Handles cross-family loading and normalization across Qwen2.5, Qwen3, Qwen3.5,
Gemma 4, Llama 3.x, and Mistral (from 4B consumer-GPU builds to 70B+ multi-GPU):
  - Parameter-count & multi-GPU VRAM sizing (no "7B" string heuristics)
  - Proportional hidden-state tap indices (preserves (-6, -4) on 28-layer 7B)
  - Multimodal tower exclusion (never attaches LoRA to vision/audio encoders)
  - Chat-template normalization (enable_thinking=False + system-role fallback)
  - Thinking-tag stripping (<think>...</think> and Gemma 4 <|channel>thought)
  - Backbone fingerprinting for safe .pt checkpoint verification
"""
import inspect
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

EXCLUDED_TOWER_TOKENS = (
    "vision_tower",
    "vision_model",
    "visual",
    "audio_tower",
    "audio_model",
    "multi_modal_projector",
    "mm_projector",
    "embed_vision",
    "embed_audio",
    "vision_encoder",
    "audio_encoder",
)

PREFERRED_TARGET_GROUPS = (
    ("q_proj", "v_proj"),
    ("qkv_proj",),
    ("query_key_value",),
    ("c_attn",),
)

_THINK_BLOCK_RE = re.compile(
    r"<think>.*?</think>|<\|channel>thought\b.*?(?:<channel\|>|<\|end\|>|\n\n)",
    flags=re.DOTALL | re.IGNORECASE,
)


def get_text_config(config: Any) -> Any:
    """Return nested text_config for multimodal models (Gemma 4, Qwen3.5, etc.)."""
    return getattr(config, "text_config", None) or config


def estimate_model_billions(model_id: str, config: Any = None) -> float:
    """Estimate total parameter count (in billions) from model ID or HF config."""
    # Match patterns like 7B, 14B, 31B, 70B, 26B-A4B, E4B (prefer leading total size)
    m = re.search(r"(?:^|[-_/])e?(\d+(?:\.\d+)?)\s*b(?:$|[-_/])", model_id, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    if config is not None:
        tc = get_text_config(config)
        n_layers = int(getattr(tc, "num_hidden_layers", 28) or 28)
        hidden = int(getattr(tc, "hidden_size", 3584) or 3584)
        inter = int(getattr(tc, "intermediate_size", hidden * 4) or (hidden * 4))
        vocab = int(getattr(tc, "vocab_size", 32000) or 32000)
        # Rough transformer parameter count: attn (~4*h^2) + mlp (~3*h*inter) + embeddings
        approx = n_layers * (4 * hidden * hidden + 3 * hidden * inter) + 2 * vocab * hidden
        return max(0.5, round(approx / 1e9, 2))
    return 7.0


def compute_tap_indices(num_layers: int) -> Tuple[int, int]:
    """Proportional negative hidden-state indices (~78.6% & ~85.7% depth).

    Resolves to exact (-6, -4) on 28-layer Qwen2.5-7B for full v0.19 checkpoint
    backward compatibility, while scaling cleanly to 40L (14B) and 80L (70B).
    """
    L = max(8, int(num_layers))
    mid_off = max(2, int(round(L * 0.214)))
    late_off = max(1, int(round(L * 0.143)))
    if mid_off <= late_off:
        mid_off = late_off + 1
    return (-mid_off, -late_off)


def is_excluded_modality_module(module_name: str) -> bool:
    """True if module belongs to a vision/audio encoder rather than the text LM."""
    parts = module_name.lower().split(".")
    return any(tok in parts for tok in EXCLUDED_TOWER_TOKENS)


def detect_target_modules(
    model: torch.nn.Module,
    preferred: Sequence[str] = ("q_proj", "v_proj"),
) -> Tuple[str, ...]:
    """Detect attention projection leaf names inside text decoder layers only."""
    linear_leaves = set()
    for name, mod in model.named_modules():
        if not name or is_excluded_modality_module(name):
            continue
        if hasattr(mod, "in_features") and hasattr(mod, "out_features"):
            linear_leaves.add(name.split(".")[-1])

    pref_hits = tuple(p for p in preferred if p in linear_leaves)
    if pref_hits:
        return pref_hits

    for group in PREFERRED_TARGET_GROUPS:
        hits = tuple(g for g in group if g in linear_leaves)
        if hits:
            return hits

    raise ValueError(
        f"Could not auto-detect LoRA target projections in text backbone. "
        f"Available linear leaves sample: {sorted(linear_leaves)[:12]}"
    )


def get_input_device(model: torch.nn.Module, fallback: str = "cuda") -> torch.device:
    """Return the exact device holding the model's input embeddings (multi-GPU safe)."""
    try:
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            return emb.weight.device
    except Exception:
        pass
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device(fallback)


def strip_thinking_blocks(text: str) -> str:
    """Remove Qwen3 <think>...</think> and Gemma 4 <|channel>thought blocks."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Handle truncated unclosed <think> if max_new_tokens cut off mid-thought
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    cleaned = cleaned.replace("<|channel>thought", "").replace("<channel|>", "")
    return cleaned.strip()


def format_chat_prompt(
    tokenizer: Any,
    messages: List[Dict[str, str]],
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    """Apply chat template safely across Qwen2.5, Qwen3, Gemma 4, Llama, and Mistral."""
    def _apply(msgs):
        try:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )

    try:
        return _apply(messages)
    except Exception as exc:
        # Fallback for templates that reject the 'system' role (e.g., Gemma 2 / Mistral v0.1)
        if "system" in str(exc).lower() and any(m.get("role") == "system" for m in messages):
            sys_parts = [m["content"] for m in messages if m.get("role") == "system"]
            non_sys = [dict(m) for m in messages if m.get("role") != "system"]
            sys_prefix = "\n\n".join(sys_parts).strip()
            if non_sys and non_sys[0].get("role") == "user":
                non_sys[0]["content"] = f"{sys_prefix}\n\n{non_sys[0]['content']}"
            else:
                non_sys.insert(0, {"role": "user", "content": sys_prefix})
            return _apply(non_sys)
        raise


def choose_load_strategy(
    model_id: str,
    config: Any = None,
    load_in_4bit: Any = "auto",
    multi_gpu: Any = "auto",
) -> Dict[str, Any]:
    """Compute precision, device_map, grad checkpointing, and batch size from real hardware."""
    has_cuda = torch.cuda.is_available()
    num_gpus = torch.cuda.device_count() if has_cuda else 0
    gpu_vrams = [
        torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
        for i in range(num_gpus)
    ]
    gpu0_vram = gpu_vrams[0] if gpu_vrams else 0.0
    total_vram = sum(gpu_vrams)
    param_b = estimate_model_billions(model_id, config)

    # Approximate weights + KV/activation headroom (GB)
    bf16_need_gb = param_b * 2.35 + 1.5
    nf4_need_gb = param_b * 0.72 + 1.8

    if not has_cuda:
        use_4bit = False
        device_map = None
    else:
        if load_in_4bit == "auto":
            use_4bit = bf16_need_gb > (total_vram * 0.78)
        else:
            use_4bit = bool(load_in_4bit)

        active_need_gb = nf4_need_gb if use_4bit else bf16_need_gb
        if multi_gpu is True or (multi_gpu == "auto" and num_gpus > 1 and active_need_gb > gpu0_vram * 0.80):
            device_map = "auto"
        else:
            device_map = {"": 0}

    active_need_gb = nf4_need_gb if use_4bit else bf16_need_gb
    free_headroom_gb = max(0.0, total_vram - active_need_gb) if has_cuda else 0.0

    use_grad_ckpt = has_cuda and (free_headroom_gb < 12.0 or param_b >= 10.0)
    if free_headroom_gb >= 10.0:
        micro_batch_size = 4
    elif free_headroom_gb >= 5.5:
        micro_batch_size = 2
    else:
        micro_batch_size = 1

    return {
        "param_b": param_b,
        "num_gpus": num_gpus,
        "gpu0_vram_gb": round(gpu0_vram, 2),
        "total_vram_gb": round(total_vram, 2),
        "use_4bit": use_4bit,
        "device_map": device_map,
        "is_sharded": device_map == "auto" and num_gpus > 1,
        "use_grad_ckpt": use_grad_ckpt,
        "micro_batch_size": micro_batch_size,
    }


def load_backbone_and_tokenizer(
    model_id: str,
    dtype: torch.dtype,
    strategy: Dict[str, Any],
    trust_remote_code: bool = False,
):
    """Load CausalLM or MultimodalLM backbone + tokenizer cleanly across HF versions."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: Dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if strategy["use_4bit"]:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs["device_map"] = strategy["device_map"]
    else:
        if strategy["device_map"] is not None:
            kwargs["device_map"] = strategy["device_map"]
        sig = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
        if "dtype" in sig:
            kwargs["dtype"] = dtype
        else:
            kwargs["torch_dtype"] = dtype

    # Prefer AutoModelForCausalLM; fall back to ImageTextToText for unified multimodal models
    loaders = [AutoModelForCausalLM]
    try:
        from transformers import AutoModelForImageTextToText
        loaders.append(AutoModelForImageTextToText)
    except ImportError:
        pass

    last_err = None
    model = None
    for loader_cls in loaders:
        try:
            model = loader_cls.from_pretrained(model_id, **kwargs)
            break
        except ValueError as err:
            last_err = err
    if model is None:
        raise last_err

    if not strategy["use_4bit"] and strategy["device_map"] is None:
        model = model.to("cpu")

    return model, tokenizer, config


def build_backbone_fingerprint(
    model: torch.nn.Module,
    model_id: str,
    tap_layers: Tuple[int, int],
    target_modules: Sequence[str],
) -> Dict[str, Any]:
    tc = get_text_config(model.config)
    return {
        "model_id": model_id,
        "arch": (getattr(model.config, "architectures", None) or [type(model).__name__])[0],
        "hidden_size": int(getattr(tc, "hidden_size", 0) or 0),
        "num_layers": int(getattr(tc, "num_hidden_layers", 0) or 0),
        "tap_layers": list(tap_layers),
        "target_modules": list(target_modules),
    }


def get_eos_token_ids(model: Any, tokenizer: Any):
    """Return full stop-token list (e.g., Gemma end-of-turn + <eos>)."""
    ids: List[int] = []
    gen_cfg = getattr(model, "generation_config", None)
    gen_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
    if isinstance(gen_eos, int):
        ids.append(gen_eos)
    elif isinstance(gen_eos, (list, tuple)):
        ids.extend(int(x) for x in gen_eos if x is not None)
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int) and tok_eos not in ids:
        ids.append(tok_eos)
    elif isinstance(tok_eos, (list, tuple)):
        for x in tok_eos:
            if x is not None and int(x) not in ids:
                ids.append(int(x))
    if not ids:
        return tok_eos
    return ids[0] if len(ids) == 1 else ids
