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
BRAIN_PATH = "kestrel_v12a_mitosis.pt"

EPISODIC_RANK = 4          # Fast high-plasticity episodic capture
LOBE_RANK = 1              # Tight compressed cortical lobe (0.009% of 1.54B base!)
EPISODIC_ALPHA = 16.0
LOBE_ALPHA = 8.0
LORA_DROPOUT = 0.05

ROUTE_GATE_DIST = 0.25
EPISODIC_EPOCHS = 35
SLEEP_BUDGET_EPOCHS = 18   # Fixed Deep-Sleep compute budget -> exceeding triggers Cortical Mitosis!
MITOSIS_CHILD_EPOCHS = 35
LR_EPISODIC = 1.6e-3
LR_LOBE = 2.4e-3

STOPWORDS = {
    "what", "who", "where", "which", "when", "why", "how", "is", "are", "was", "were",
    "the", "a", "an", "of", "in", "on", "to", "for", "at", "by", "from", "with", "do",
    "does", "state", "name", "identify", "tell", "me", "question", "answer", "capital",
    "city", "primary", "fuel", "commander", "docking", "code", "station", "colony",
    "base", "citadel", "outpost", "spire", "vault", "haven", "reach", "gate",
}


def content_words(text):
    cleaned = re.sub(r"'s\b", "", text.lower())
    words = re.findall(r"[a-zA-Z]+", cleaned)
    filtered = [w for w in words if len(w) > 1 and w not in STOPWORDS]
    return filtered if filtered else words


# 1. MULTI-LOBE CORTICAL LoRA LAYER (PRUNABLE RANK-4 EPISODIC + MITOSIS-CAPABLE RANK-1 LOBES)
class MitosisController:
    def __init__(self):
        self.mode = "base"   # "base" | "episodic" | "lobe"
        self.active_idx = -1
        self.training_mode = False


class KestrelMitosisLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, controller: MitosisController):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.controller = controller
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features

        self.ep_scale = EPISODIC_ALPHA / EPISODIC_RANK
        self.lobe_scale = LOBE_ALPHA / LOBE_RANK

        self.ep_A = nn.ParameterList()
        self.ep_B = nn.ParameterList()
        self.lobe_A = nn.ParameterList()
        self.lobe_B = nn.ParameterList()

    def add_episodic(self):
        dev = self.base.weight.device
        self.ep_A.append(nn.Parameter(torch.randn(EPISODIC_RANK, self.in_features, device=dev, dtype=torch.float32) * 0.02))
        self.ep_B.append(nn.Parameter(torch.zeros(self.out_features, EPISODIC_RANK, device=dev, dtype=torch.float32)))

    def freeze_episodic(self, idx):
        self.ep_A[idx].requires_grad = False
        self.ep_B[idx].requires_grad = False

    def episodic_params(self, idx):
        return [self.ep_A[idx], self.ep_B[idx]]

    def prune_all_episodic(self):
        self.ep_A = nn.ParameterList()
        self.ep_B = nn.ParameterList()

    def add_lobe(self):
        dev = self.base.weight.device
        self.lobe_A.append(nn.Parameter(torch.randn(LOBE_RANK, self.in_features, device=dev, dtype=torch.float32) * 0.02))
        self.lobe_B.append(nn.Parameter(torch.zeros(self.out_features, LOBE_RANK, device=dev, dtype=torch.float32)))

    def reset_lobe(self, idx):
        with torch.no_grad():
            self.lobe_A[idx].normal_(mean=0.0, std=0.02)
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
        if mode == "base" or idx < 0:
            return base_out

        h = F.dropout(x.float(), p=LORA_DROPOUT, training=self.controller.training_mode)
        if mode == "episodic":
            delta = F.linear(F.linear(h, self.ep_A[idx]), self.ep_B[idx]) * self.ep_scale
            return base_out + delta.to(base_out.dtype)
        if mode == "lobe":
            delta = F.linear(F.linear(h, self.lobe_A[idx]), self.lobe_B[idx]) * self.lobe_scale
            return base_out + delta.to(base_out.dtype)
        return base_out


# 2. KESTREL-12A: CORTICAL MITOSIS CONTINUAL ENGINE (1.54B SCALE-UP)
class KestrelMitosisBrain:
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

        with torch.no_grad():
            emb_w = self.model.get_input_embeddings().weight.float()
            vocab = self.tokenizer.get_vocab()
            ascii_ids = [
                tid for tok, tid in vocab.items()
                if tid < emb_w.shape[0] and re.fullmatch(r"[\u0120]?[A-Za-z]+", tok)
            ]
            self.emb_mean = emb_w[ascii_ids].mean(dim=0) if ascii_ids else emb_w.mean(dim=0)

        self.base_params = sum(p.numel() for p in self.model.parameters())
        self.controller = MitosisController()
        self.lora_layers = []
        for _, module in self.model.named_modules():
            for attr in ("q_proj", "v_proj"):
                if hasattr(module, attr) and isinstance(getattr(module, attr), nn.Linear):
                    wrapped = KestrelMitosisLoRALinear(getattr(module, attr), self.controller)
                    setattr(module, attr, wrapped)
                    self.lora_layers.append(wrapped)

        self.domains = []  # {"name", "proto", "centroid", "owner": ("episodic"|"lobe", idx), "cues": [...]}
        self.mitosis_events = 0
        self.per_ep_params = sum(EPISODIC_RANK * (l.in_features + l.out_features) for l in self.lora_layers)
        self.per_lobe_params = sum(LOBE_RANK * (l.in_features + l.out_features) for l in self.lora_layers)

        print(
            f"Kestrel-12A Ready | Frozen Base: {self.base_params:,} params\n"
            f"  Episodic Rank-{EPISODIC_RANK}: +{self.per_ep_params:,} ({100.0 * self.per_ep_params / self.base_params:.3f}% of base) | "
            f"Cortical Lobe Rank-{LOBE_RANK}: +{self.per_lobe_params:,} ({100.0 * self.per_lobe_params / self.base_params:.4f}% of base)\n"
        )

    def num_lobes(self):
        return len(self.lora_layers[0].lobe_A)

    def num_episodic(self):
        return len(self.lora_layers[0].ep_A)

    def total_lora_params(self):
        return self.num_lobes() * self.per_lobe_params + self.num_episodic() * self.per_ep_params

    def embed_span(self, text):
        ids = self.tokenizer(text.lower().strip(), return_tensors="pt", add_special_tokens=False)["input_ids"].to(DEVICE)
        with torch.no_grad():
            e = self.model.get_input_embeddings()(ids).float().squeeze(0) - self.emb_mean
            sig = torch.cat([e[0], e[-1], e.mean(dim=0)], dim=0)
            return F.normalize(sig, dim=0)

    def route_question(self, question):
        if not self.domains:
            return ("base", -1), 1.0
        words = content_words(question)
        if not words:
            return ("base", -1), 1.0
        spans = list(words) + [f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)]
        q_embs = torch.stack([self.embed_span(sp) for sp in spans], dim=0)

        best_owner, best_dist = ("base", -1), float("inf")
        for dom in self.domains:
            d = 1.0 - float(torch.matmul(q_embs, dom["proto"].T).max().item())
            if d < best_dist:
                best_dist = d
                best_owner = dom["owner"]
        if best_dist > ROUTE_GATE_DIST:
            return ("base", -1), best_dist
        return best_owner, best_dist

    def generate_batch(self, questions, owner, max_new_tokens=20):
        """Fast left-padded batched greedy generation on GPU."""
        if not questions:
            return []
        mode, idx = owner
        self.controller.mode = mode
        self.controller.active_idx = idx
        self.controller.training_mode = False

        prompts = [f"Question: {q}\nAnswer:" for q in questions]
        old_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(DEVICE)
        self.tokenizer.padding_side = old_side

        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        gen_only = out_ids[:, inputs["input_ids"].shape[1]:]
        texts = self.tokenizer.batch_decode(gen_only, skip_special_tokens=True)
        return [t.strip().split("\n")[0].strip() for t in texts]

    def _train_slot(self, params, mode, idx, qa_pairs, epochs, lr, verify_pairs=None):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

        raw = []
        for q, a in qa_pairs:
            pref = f"Question: {q}\nAnswer:"
            full = f"{pref} {a}{self.tokenizer.eos_token}"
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
        verified_ok = False
        for ep in range(epochs):
            self.controller.mode = mode
            self.controller.active_idx = idx
            self.controller.training_mode = True

            opt.zero_grad()
            loss = self.model(input_ids=batch_ids, attention_mask=batch_mask, labels=batch_labels).loss
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            final_loss = float(loss.item())

            if final_loss < 0.015 and (ep + 1) >= 8:
                if verify_pairs is None:
                    verified_ok = True
                    break
                preds = self.generate_batch([q for q, _ in verify_pairs], (mode, idx))
                hits = sum(int(ans.lower() in p.lower()) for p, (_, ans) in zip(preds, verify_pairs))
                if hits == len(verify_pairs):
                    verified_ok = True
                    break

        self.controller.training_mode = False
        if not verified_ok and verify_pairs is not None:
            preds = self.generate_batch([q for q, _ in verify_pairs], (mode, idx))
            hits = sum(int(ans.lower() in p.lower()) for p, (_, ans) in zip(preds, verify_pairs))
            verified_ok = (hits == len(verify_pairs))
            return ep + 1, final_loss, hits, len(verify_pairs)

        n_v = len(verify_pairs) if verify_pairs is not None else len(qa_pairs)
        return ep + 1, final_loss, n_v, n_v

    # --- WAKE: FAST EPISODIC ACQUISITION ---
    def learn_episodic_world(self, name, facts):
        subjects = sorted({s for s, _, _ in facts})
        proto_texts = []
        for s in subjects:
            proto_texts.append(s)
            cw = content_words(s)
            if cw:
                proto_texts.append(cw[0])
        proto = torch.stack([self.embed_span(t) for t in sorted(set(proto_texts))], dim=0)
        centroid = F.normalize(proto.mean(dim=0), dim=0)

        for layer in self.lora_layers:
            layer.add_episodic()
        ep_idx = self.num_episodic() - 1

        qa_pairs, cues = [], []
        for subj, pred, val in facts:
            q1 = f"What is the {pred} of {subj}?"
            q2 = f"Identify the {pred} for {subj}."
            a = f"The {pred} of {subj} is {val}."
            qa_pairs.extend([(q1, a), (q2, a)])
            cues.extend([q1, q2])

        params = [p for layer in self.lora_layers for p in layer.episodic_params(ep_idx)]
        eps, loss, _, _ = self._train_slot(params, "episodic", ep_idx, qa_pairs, EPISODIC_EPOCHS, LR_EPISODIC)
        for layer in self.lora_layers:
            layer.freeze_episodic(ep_idx)

        self.domains.append({
            "name": name, "proto": proto, "centroid": centroid,
            "owner": ("episodic", ep_idx), "cues": cues,
        })
        print(f"  [EPISODIC #{ep_idx}] {name:<10} mastered in {eps:2d} eps (loss={loss:.3f}) | Active LoRA: {self.total_lora_params():,}")

    # --- UNSUPERVISED SPHERICAL 2-MEANS BIFURCATION ---
    def _split_domains_2means(self, dom_list):
        """Split overloaded lobe's worlds into 2 maximally distant semantic hemispheres."""
        n = len(dom_list)
        C = torch.stack([d["centroid"] for d in dom_list], dim=0)  # [N, 3D]
        sim_mat = torch.matmul(C, C.T)
        # Seed with the two most dissimilar worlds
        min_flat = int(torch.argmin(sim_mat).item())
        s0, s1 = min_flat // n, min_flat % n
        mu0, mu1 = C[s0].clone(), C[s1].clone()

        for _ in range(10):
            d0 = torch.matmul(C, mu0)
            d1 = torch.matmul(C, mu1)
            g0 = [i for i in range(n) if d0[i] >= d1[i]]
            g1 = [i for i in range(n) if d0[i] < d1[i]]
            if not g0 or not g1:
                break
            mu0 = F.normalize(C[g0].mean(dim=0), dim=0)
            mu1 = F.normalize(C[g1].mean(dim=0), dim=0)

        # Balance guard so mitosis genuinely halves capacity load
        scores = (torch.matmul(C, mu0) - torch.matmul(C, mu1)).tolist()
        order = sorted(range(n), key=lambda i: scores[i], reverse=True)
        mid = n // 2
        left = [dom_list[i] for i in order[:mid]]
        right = [dom_list[i] for i in order[mid:]]
        return left, right

    def _consolidate_lobe_recursive(self, lobe_idx, assigned_doms, teacher_map, budget_epochs):
        """
        Try compressing `assigned_doms` into a single Rank-1 Cortical Lobe within `budget_epochs`.
        If self-verification fails -> SATURATION DETECTED -> Fire CORTICAL MITOSIS!
        """
        dreams = []
        verify_cues = []
        for dom in assigned_doms:
            pairs = teacher_map[dom["name"]]
            dreams.extend(pairs)
            verify_cues.extend(pairs[::2])  # 4 canonical facts per world

        for layer in self.lora_layers:
            layer.reset_lobe(lobe_idx)
        params = [p for layer in self.lora_layers for p in layer.lobe_params(lobe_idx)]
        eps, loss, hits, tot = self._train_slot(
            params, "lobe", lobe_idx, dreams, budget_epochs, LR_LOBE, verify_pairs=verify_cues
        )

        # Case 1: Fits cleanly within cortical budget -> Freeze & done!
        if hits == tot or len(assigned_doms) <= 1:
            for layer in self.lora_layers:
                layer.freeze_lobe(lobe_idx)
            for dom in assigned_doms:
                dom["owner"] = ("lobe", lobe_idx)
            names = [d["name"] for d in assigned_doms]
            print(
                f"  [LOBE #{lobe_idx} OK] Absorbed {len(assigned_doms)} worlds {names} "
                f"in {eps}/{budget_epochs} eps (loss={loss:.3f}, verify={hits}/{tot})"
            )
            return

        # Case 2: GENUINE CAPACITY SATURATION -> CORTICAL MITOSIS!
        self.mitosis_events += 1
        left_doms, right_doms = self._split_domains_2means(assigned_doms)
        for layer in self.lora_layers:
            layer.add_lobe()
        child_b_idx = self.num_lobes() - 1

        print(
            f"  >>> [CORTICAL MITOSIS #{self.mitosis_events}] Lobe #{lobe_idx} SATURATED on {len(assigned_doms)} worlds "
            f"(verify={hits}/{tot}, loss={loss:.3f} after {eps}-ep budget)!\n"
            f"      Bifurcating via Spherical 2-Means -> Lobe #{lobe_idx} ({[d['name'] for d in left_doms]}) "
            f"+ NEW Lobe #{child_b_idx} ({[d['name'] for d in right_doms]})"
        )
        self._consolidate_lobe_recursive(lobe_idx, left_doms, teacher_map, MITOSIS_CHILD_EPOCHS)
        self._consolidate_lobe_recursive(child_b_idx, right_doms, teacher_map, MITOSIS_CHILD_EPOCHS)

    # --- DEEP SLEEP WITH AUTOMATIC CORTICAL MITOSIS ---
    def deep_sleep(self, wave_label):
        pre_params = self.total_lora_params()
        pre_ep = self.num_episodic()
        print(f"\n=== {wave_label}: DEEP SLEEP ({len(self.domains)} total worlds, {pre_ep} new episodic) ===")

        # Step 1: Extract self-replayed teacher dreams from ALL current owners (ZERO raw labels!)
        teacher_map = {}
        for dom in self.domains:
            preds = self.generate_batch(dom["cues"], dom["owner"])
            teacher_map[dom["name"]] = list(zip(dom["cues"], preds))

        # Step 2: Assign new episodic worlds to existing lobes (or spawn Lobe #0 on Wave 1)
        if self.num_lobes() == 0:
            for layer in self.lora_layers:
                layer.add_lobe()
            lobe_groups = {0: list(self.domains)}
            touched_lobes = [0]
        else:
            lobe_groups = {i: [] for i in range(self.num_lobes())}
            new_ep_doms = []
            for dom in self.domains:
                if dom["owner"][0] == "lobe":
                    lobe_groups[dom["owner"][1]].append(dom)
                else:
                    new_ep_doms.append(dom)

            touched_set = set()
            for dom in new_ep_doms:
                # Route new world to semantically closest cortical lobe
                best_lobe, best_sim = 0, -2.0
                for l_idx, g_doms in lobe_groups.items():
                    l_centroid = F.normalize(torch.stack([d["centroid"] for d in g_doms], dim=0).mean(dim=0), dim=0)
                    sim = float(torch.dot(dom["centroid"], l_centroid).item())
                    if sim > best_sim:
                        best_sim = sim
                        best_lobe = l_idx
                lobe_groups[best_lobe].append(dom)
                touched_set.add(best_lobe)
            touched_lobes = sorted(touched_set)

        # Step 3: Consolidate touched lobes (triggers Cortical Mitosis automatically if saturated!)
        for l_idx in touched_lobes:
            self._consolidate_lobe_recursive(l_idx, lobe_groups[l_idx], teacher_map, SLEEP_BUDGET_EPOCHS)

        # Step 4: Prune ALL temporary episodic adapters
        for layer in self.lora_layers:
            layer.prune_all_episodic()

        linear_ep_params = len(self.domains) * self.per_ep_params
        post_params = self.total_lora_params()
        print(
            f"  [SLEEP COMPLETE] Pruned {pre_ep} episodic experts | Active Lobes: {self.num_lobes()} "
            f"({post_params:,} params vs {linear_ep_params:,} linear -> {linear_ep_params / post_params:.1f}x compression!)\n"
        )

    def eval_worlds(self, world_list, force_base=False):
        hits, total = 0, 0
        per_world = []
        for name, facts in world_list:
            qs = [f"What is the {pred} of {subj}?" for subj, pred, _ in facts]
            owner = ("base", -1) if force_base else self.route_question(qs[0])[0]
            preds = self.generate_batch(qs, owner)
            h = sum(int(val.lower() in p.lower()) for p, (_, _, val) in zip(preds, facts))
            per_world.append((name, h, len(facts), owner))
            hits += h
            total += len(facts)
        return hits, total, per_world

    def save_brain(self, path=BRAIN_PATH):
        payload = {
            "num_lobes": self.num_lobes(),
            "lobe_state": [
                {"A": [a.detach().cpu() for a in l.lobe_A], "B": [b.detach().cpu() for b in l.lobe_B]}
                for l in self.lora_layers
            ],
            "domains": [
                {
                    "name": d["name"],
                    "proto": d["proto"].detach().cpu(),
                    "centroid": d["centroid"].detach().cpu(),
                    "owner": d["owner"],
                    "cues": d["cues"],
                }
                for d in self.domains
            ],
        }
        torch.save(payload, path)
        mb = os.path.getsize(path) / (1024 * 1024)
        print(f"Saved {len(self.domains)}-world Mitosis Brain -> {path} ({mb:.2f} MB vs ~3,090 MB base model!)")
        return mb

    def wipe_memory(self):
        for l in self.lora_layers:
            l.clear_all()
        self.domains = []
        self.controller.mode = "base"

    def load_brain(self, path=BRAIN_PATH):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.wipe_memory()
        n = payload["num_lobes"]
        for l, st in zip(self.lora_layers, payload["lobe_state"]):
            for i in range(n):
                l.add_lobe()
                with torch.no_grad():
                    l.lobe_A[i].copy_(st["A"][i].to(DEVICE))
                    l.lobe_B[i].copy_(st["B"][i].to(DEVICE))
                l.freeze_lobe(i)
        for d in payload["domains"]:
            self.domains.append({
                "name": d["name"],
                "proto": d["proto"].to(DEVICE),
                "centroid": d["centroid"].to(DEVICE),
                "owner": tuple(d["owner"]),
                "cues": d["cues"],
            })
        print(f"Cold-loaded {n} frozen cortical lobes ({len(self.domains)} worlds, {self.total_lora_params():,} params)!")


# ==============================================================================
# 12 INTERFERING WORLDS (4 WAVES x 3 WORLDS — ALL SHARE THE SAME 4 PREDICATES!)
# ==============================================================================
WAVES = [
    ("WAVE 1", [
        ("Aethelgard", [("Aethelgard", "capital city", "Solspire"), ("Aethelgard", "primary fuel", "Aether-4"), ("Aethelgard", "commander", "Archon Vael"), ("Aethelgard", "docking code", "SUN-11")]),
        ("Valkyrie",   [("Valkyrie",   "capital city", "Frostgate"), ("Valkyrie",   "primary fuel", "Cryo-9"),   ("Valkyrie",   "commander", "Captain Orin"), ("Valkyrie",   "docking code", "OMEGA-99")]),
        ("Zephria",    [("Zephria",    "capital city", "Windhaven"), ("Zephria",    "primary fuel", "Tidal-3"),  ("Zephria",    "commander", "Marshal Kael"), ("Zephria",    "docking code", "GALE-42")]),
    ]),
    ("WAVE 2", [
        ("Hyperion",   [("Hyperion",   "capital city", "Dawnspire"), ("Hyperion",   "primary fuel", "Helium-3"), ("Hyperion",   "commander", "Dr. Nira"),     ("Hyperion",   "docking code", "NOVA-44")]),
        ("Solaris",    [("Solaris",    "capital city", "Heliopolis"),("Solaris",    "primary fuel", "Deut-7"),   ("Solaris",    "commander", "Prefect Talia"),("Solaris",    "docking code", "APEX-12")]),
        ("Obsidian",   [("Obsidian",   "capital city", "Ashkeep"),   ("Obsidian",   "primary fuel", "Void-6"),   ("Obsidian",   "commander", "Captain Rusk"), ("Obsidian",   "docking code", "UMBRA-88")]),
    ]),
    ("WAVE 3", [
        ("Borealis",   [("Borealis",   "capital city", "Glaciera"),  ("Borealis",   "primary fuel", "Xenon-5"),  ("Borealis",   "commander", "Admiral Soren"),("Borealis",   "docking code", "FROST-71")]),
        ("Calypso",    [("Calypso",    "capital city", "Coralia"),   ("Calypso",    "primary fuel", "Brine-2"),  ("Calypso",    "commander", "Warden Lyra"),  ("Calypso",    "docking code", "REEF-29")]),
        ("Drakkar",    [("Drakkar",    "capital city", "Ironhold"),  ("Drakkar",    "primary fuel", "Magma-8"),  ("Drakkar",    "commander", "Lord Torin"),   ("Drakkar",    "docking code", "FORGE-63")]),
    ]),
    ("WAVE 4", [
        ("Elysium",    [("Elysium",    "capital city", "Veridia"),   ("Elysium",    "primary fuel", "Bio-10"),   ("Elysium",    "commander", "Consul Rhea"),  ("Elysium",    "docking code", "LEAF-55")]),
        ("Fornax",     [("Fornax",     "capital city", "Cinderfall"),("Fornax",     "primary fuel", "Plasma-12"),("Fornax",     "commander", "General Dax"),  ("Fornax",     "docking code", "SPARK-90")]),
        ("Galatea",    [("Galatea",    "capital city", "Pearlport"), ("Galatea",    "primary fuel", "Hydro-15"), ("Galatea",    "commander", "Envoy Maren"),  ("Galatea",    "docking code", "TIDE-34")]),
    ]),
]

GENERAL_EXAM = [
    ("What is the capital of France?", "Paris"),
    ("What is 15 + 27?", "42"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What chemical element has the symbol O?", "Oxygen"),
]

# ==============================================================================
# RUN KESTREL-12A
# ==============================================================================
torch.manual_seed(42)
t0 = time.time()

k12a = KestrelMitosisBrain()
seen_worlds = []
w1_score = None

for wave_name, wave_worlds in WAVES:
    print(f"--- {wave_name}: Learning {len(wave_worlds)} New Worlds ---")
    for w_name, facts in wave_worlds:
        k12a.learn_episodic_world(w_name, facts)
        seen_worlds.append((w_name, facts))
    k12a.deep_sleep(f"{wave_name} DEEP SLEEP")
    h, n, det = k12a.eval_worlds(seen_worlds)
    if w1_score is None:
        w1_score = h
    print(f"After {wave_name} ({k12a.num_lobes()} lobe(s), {k12a.total_lora_params():,} params) -> {h}/{n} ({100.0 * h / n:.1f}%)\n")

# Final Full 12-World Exam + BWT + General Knowledge Non-Interference
fin_h, fin_n, fin_det = k12a.eval_worlds(seen_worlds)
w1_final = sum(h for _, h, _, _ in fin_det[:3])
bwt = ((w1_final - w1_score) / 12.0) * 100.0

g_hits, g_abs = 0, 0
for q, tr in GENERAL_EXAM:
    owner, _ = k12a.route_question(q)
    ans = k12a.generate_batch([q], owner)[0]
    g_hits += int(tr.lower() in ans.lower())
    g_abs += int(owner[0] == "base")

print("=== FINAL 12-WORLD CORTICAL MITOSIS REPORT (Qwen2.5-1.5B-Instruct) ===")
for name, h, n, owner in fin_det:
    print(f"  {name:<11} -> {h}/{n}  [Routed: {owner[0].upper()} #{owner[1]}]")
print(
    f"\nTotal Accuracy: {fin_h}/{fin_n} ({100.0 * fin_h / fin_n:.1f}%) | Wave-1 BWT: {bwt:+.1f}%\n"
    f"Cortical Mitosis Events: {k12a.mitosis_events} | Final Lobes: {k12a.num_lobes()} "
    f"({k12a.total_lora_params():,} params vs {12 * k12a.per_ep_params:,} linear episodic -> "
    f"{(12 * k12a.per_ep_params) / k12a.total_lora_params():.1f}x compression!)\n"
    f"General Knowledge: {g_hits}/4 (Base LLM Abstention: {g_abs}/4)\n"
)

# Cold-Boot Persistence Proof
k12a.save_brain(BRAIN_PATH)
k12a.wipe_memory()
wh, wn, _ = k12a.eval_worlds(seen_worlds, force_base=True)
print(f"After Wipe (Bare 1.5B Base) -> {wh}/{wn}")

k12a.load_brain(BRAIN_PATH)
rh, rn, _ = k12a.eval_worlds(seen_worlds)
print(f"After Cold Reload           -> {rh}/{rn} | Wall Time: {time.time() - t0:.1f}s")

# Free T4 VRAM cleanly before Kestrel-12B
del k12a
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print("[VRAM Cleared — Ready for Kestrel-12B!]")