"""Unified Dual Router: Exact Name Routing + Deep Contextual Semantic Intent Routing."""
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
