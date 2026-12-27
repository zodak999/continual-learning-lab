"""Unified Keyword-Free Semantic Intent Router (Model-Agnostic Top-K Retrieval)."""
import re
import torch
import torch.nn.functional as F

from kestrel.backbone import (
    compute_tap_indices,
    format_chat_prompt,
    get_eos_token_ids,
    get_input_device,
    get_text_config,
    strip_thinking_blocks,
)

BG_CALIBRATION_PROMPTS = [
    "Hello, how are you doing today?",
    "What is the currency of Japan?",
    "Who painted the Mona Lisa?",
    "What is the largest ocean on Earth?",
    "Explain photosynthesis in one sentence.",
    "What is 8 multiplied by 7?",
    "How many days are in a leap year?",
    "Translate good morning into Spanish.",
    "Who discovered gravity?",
    "Write a short poem about autumn leaves.",
    "What is the speed of light in a vacuum?",
    "Tell me an interesting historical fact.",
]


class SemanticIntentRouter:
    def __init__(self, model, tokenizer, controller, device, tap_layers=None):
        self.model = model
        self.tokenizer = tokenizer
        self.controller = controller
        self.device = device
        self.input_device = get_input_device(model, device)
        self.eos_token_id = get_eos_token_ids(model, tokenizer)

        if tap_layers is None:
            tc = get_text_config(model.config)
            n_layers = int(getattr(tc, "num_hidden_layers", 28) or 28)
            self.tap_layers = compute_tap_indices(n_layers)
        else:
            self.tap_layers = (int(tap_layers[0]), int(tap_layers[1]))

        raw_bg = torch.stack([self._raw_intent_vector(q) for q in BG_CALIBRATION_PROMPTS], dim=0)
        self.bg_mean = raw_bg.mean(dim=0)
        self.bg_bank = F.normalize(raw_bg - self.bg_mean, dim=1)

    def _raw_intent_vector(self, text):
        self.controller.mode = "base"
        self.controller.active_idx = -1
        pref = "Analyze the exact user topic, fact, or task below:\n"
        suff = "\nCore intent:"
        p_ids = self.tokenizer(pref, add_special_tokens=False)["input_ids"]
        pt_ids = self.tokenizer(pref + text.strip(), add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(pref + text.strip() + suff, return_tensors="pt")["input_ids"].to(self.input_device)

        t_mid, t_late = self.tap_layers
        with torch.no_grad():
            out = self.model(input_ids=full_ids, output_hidden_states=True, use_cache=False)
            h_mid = out.hidden_states[t_mid][0].float().to(self.device)
            h_late = out.hidden_states[t_late][0].float().to(self.device)
            del out

        start, end = len(p_ids), min(len(pt_ids), h_mid.shape[0])
        mean_vec = h_mid[start:end].mean(dim=0) if end > start else h_mid.mean(dim=0)
        return torch.cat([mean_vec, h_late[-1]], dim=0)

    def embed_intent(self, text):
        return F.normalize(self._raw_intent_vector(text) - self.bg_mean, dim=0)

    def _top_k_sim(self, q_emb, bank, k=3):
        sims = torch.matmul(bank, q_emb)
        return float(torch.topk(sims, min(k, sims.shape[0])).values.mean().item())

    def dream_intent_bank(self, label, description, kind="fact", n_dreams=6):
        """Dream keyword-free paraphrases so natural queries route without exact names."""
        self.controller.mode = "base"
        self.controller.active_idx = -1
        clean_desc = re.sub(rf"\b{re.escape(label)}\b", "this", description, flags=re.IGNORECASE).strip()

        if kind == "fact":
            user_msg = (
                f"Write {n_dreams} short, diverse natural questions a user might ask to recall this memory:\n"
                f"Memory topic/question: {clean_desc}\n"
                f"Output ONLY {n_dreams} questions, one per line."
            )
        else:
            user_msg = (
                f"Write {n_dreams} short, diverse plain-English ways a user might ask to run this exact calculation:\n"
                f"Operation: {clean_desc}\n"
                f"NEVER mention '{label}'. Output ONLY {n_dreams} lines."
            )

        chat = format_chat_prompt(
            self.tokenizer,
            [
                {"role": "system", "content": f"Output {n_dreams} concise, diverse lines only."},
                {"role": "user", "content": user_msg},
            ],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(chat, return_tensors="pt").to(self.input_device)
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs, max_new_tokens=180, do_sample=True, temperature=0.7, top_p=0.92,
                eos_token_id=self.eos_token_id, pad_token_id=self.tokenizer.pad_token_id,
            )
        raw = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        raw = strip_thinking_blocks(raw)

        dreams = [clean_desc]
        for ln in raw.split("\n"):
            s = re.sub(r"^\s*[\d\-\*\•]+[\.\)\:]?\s*", "", ln).strip().strip('"').strip("'")
            if len(s.split()) >= 3 and (kind == "fact" or label.lower() not in s.lower()):
                dreams.append(s)
        dreams = dreams[: n_dreams + 1]

        bank = torch.stack([self.embed_intent(d) for d in dreams], dim=0)
        centroid = F.normalize(bank.mean(dim=0), dim=0)
        neg_max = max(self._top_k_sim(b, bank, k=3) for b in self.bg_bank)
        tau = max(neg_max + 0.06, 0.24)
        return bank, centroid, tau

    def retrieve_candidates(self, query, entries, top_k=3):
        """Stage 1 Coarse Neural Retrieval: returns Top-K plausible candidates for reranking."""
        if not entries:
            return [], 0.0, 0.0
        q_emb = self.embed_intent(query)
        bg_score = self._top_k_sim(q_emb, self.bg_bank, k=2)

        scored = []
        for entry in entries:
            sc = self._top_k_sim(q_emb, entry["intent_bank"], k=3)
            scored.append((entry, sc, entry["tau"]))
        scored.sort(key=lambda x: x[1], reverse=True)

        best_sc = scored[0][1]
        cands = [
            (e, sc, tau) for e, sc, tau in scored[:top_k]
            if sc >= max(tau - 0.08, 0.18) and sc >= bg_score - 0.02
        ]
        return cands, best_sc, bg_score

    def state_dict(self):
        return {
            "bg_mean": self.bg_mean.detach().cpu(),
            "bg_bank": self.bg_bank.detach().cpu(),
            "tap_layers": list(self.tap_layers),
        }

    def load_state_dict(self, state):
        self.bg_mean = state["bg_mean"].to(self.device)
        self.bg_bank = state["bg_bank"].to(self.device)
        if "tap_layers" in state and state["tap_layers"]:
            self.tap_layers = (int(state["tap_layers"][0]), int(state["tap_layers"][1]))
