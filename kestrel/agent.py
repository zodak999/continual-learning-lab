"""KestrelAgent v0.16: 3B-Ready Parallel Wake Self-Play + Generalization-Gated Procedural Mitosis."""
import gc
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .lora import DualLoRAController, KestrelDualLoRALinear
from .router import SemanticIntentRouter
from .sandbox import extract_python_module, verify_asserts, verify_io_cases


def _spec_total(spec):
    return len(spec["cases"]) if spec["kind"] == "io" else len(spec["lines"])


class KestrelAgent:
    def __init__(
        self,
        model_id="Qwen/Qwen2.5-3B-Instruct",
        episodic_rank=8,
        lobe_rank=1,
        target_modules=("q_proj", "v_proj"),
        route_gate_dist=0.25,
        sleep_budget_epochs=20,
        mitosis_child_epochs=38,
        lr_episodic=1.6e-3,
        lr_lobe=2.8e-3,
        micro_batch_size=None,
        gen_batch_size=None,
        max_code_tokens=240,
    ):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        else:
            self.dtype = torch.float32
            gpu_name, vram_gb = "CPU", 0.0

        # Auto-tune batch sizes for T4 (15GB), L4 (22GB), or A100 (40-80GB)
        if micro_batch_size is None:
            micro_batch_size = 12 if vram_gb >= 35 else (6 if vram_gb >= 20 else 2)
        if gen_batch_size is None:
            gen_batch_size = 24 if vram_gb >= 35 else (16 if vram_gb >= 20 else 8)

        self.episodic_rank = episodic_rank
        self.lobe_rank = lobe_rank
        self.sleep_budget_epochs = sleep_budget_epochs
        self.mitosis_child_epochs = mitosis_child_epochs
        self.lr_episodic = lr_episodic
        self.lr_lobe = lr_lobe
        self.micro_batch_size = micro_batch_size
        self.gen_batch_size = gen_batch_size
        self.max_code_tokens = max_code_tokens

        print(
            f"[KestrelAgent v0.16] Loading {model_id} on {gpu_name} ({vram_gb:.1f} GB, {self.dtype}) | "
            f"mb={micro_batch_size}, gen_bs={gen_batch_size}...",
            flush=True,
        )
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
            f"[KestrelAgent v0.16] Ready | Base: {self.base_params:,} params | Layers: {len(self.lora_layers)}\n"
            f"  Episodic Rank-{episodic_rank}: +{self.per_ep_params:,} ({100.0 * self.per_ep_params / self.base_params:.3f}%) | "
            f"Cortical Code Lobe Rank-{lobe_rank}: +{self.per_lobe_params:,} ({100.0 * self.per_lobe_params / self.base_params:.4f}%)\n"
            f"  Unified Semantic Intent Router calibrated (dim={self.router.bg_mean.shape[0]})\n",
            flush=True,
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

    # --- PARALLEL BATCHED WAKE SELF-PLAY (13 TRIES IN 4 GPU CALLS!) ---
    def wake_self_discover(self, func_name, signature, spec, train_spec, retry_rounds=3, batch_k=4):
        """
        Round 0: 1 greedy Pass@1 attempt (exact Base LLM Pass@1 benchmark).
        Rounds 1..retry_rounds: `batch_k` parallel sampled candidates per GPU call with unit-test feedback.
        """
        self.controller.mode = "base"
        self.controller.active_idx = -1
        last_err = None
        tries_used = 0
        temps = (0.55, 0.72, 0.88, 0.92)

        for r_idx in range(1 + retry_rounds):
            is_greedy = (r_idx == 0)
            k = 1 if is_greedy else batch_k
            msg = (
                f"Write a concise, bug-free Python function with exact signature `{signature}`.\n"
                f"Specification: {spec}\n"
                f"Output ONLY the Python function (and any needed stdlib import). No examples or explanation."
            )
            if last_err and not is_greedy:
                msg += f"\nPrevious attempt failed unit test: {last_err}\nFix the bug and output ONLY the corrected code."

            chat = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": "You write clean, bug-free Python functions. Output code only."},
                 {"role": "user", "content": msg}],
                tokenize=False, add_generation_prompt=True,
            )
            inputs = self.tokenizer(chat, return_tensors="pt").to(self.device)
            prompt_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_code_tokens,
                    do_sample=(not is_greedy),
                    num_return_sequences=k,
                    temperature=(None if is_greedy else temps[min(r_idx - 1, len(temps) - 1)]),
                    top_p=(None if is_greedy else 0.92),
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            round_err = None
            for j in range(out_ids.shape[0]):
                tries_used += 1
                raw = self.tokenizer.decode(out_ids[j][prompt_len:], skip_special_tokens=True)
                code = extract_python_module(raw, func_name)
                passed, total, err = self.verify_skill_code(code, func_name, train_spec)
                if passed == total:
                    return code, tries_used, is_greedy
                if round_err is None:
                    round_err = err
            last_err = round_err

        return None, tries_used, False

    # --- MICRO-BATCHED TRAINING + HELD-OUT GENERALIZATION MITOSIS GATE ---
    def _build_skill_pairs(self, func_name, code):
        """4 trained prompt templates (NEVER includes the validation or final-test phrasings!)."""
        prompts = [
            f"Write the Python function {func_name}.",
            f"Implement {func_name} in Python.",
            f"Provide the Python implementation of the skill called {func_name}.",
            f"Define the Python skill {func_name}.",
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

        def _exec_verify_generalization():
            """
            GENERALIZATION GATE: verifies BOTH canonical trained prompt AND an UNSEEN
            validation phrasing (`Output the Python function ...`) never seen in training!
            Catches phrasing overfitting early and fires Procedural Cortical Mitosis!
            """
            v_prompts, v_names = [], []
            for sk in verify_skills:
                v_prompts.append(f"Write the Python function {sk['name']}.")
                v_names.append(sk["name"])
                v_prompts.append(f"Output the Python function {sk['name']}.")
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

            if verify_skills and final_loss < 0.015 and (ep + 1) >= 8 and ((ep + 1) % 2 == 0 or final_loss < 0.005):
                v_hits, v_tot = _exec_verify_generalization()
                if v_hits == v_tot:
                    verified_ok = True
                    break

        self.controller.training_mode = False
        if verify_skills and not verified_ok:
            v_hits, v_tot = _exec_verify_generalization()

        del micro_batches, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return ep + 1, final_loss, v_hits, v_tot

    def learn_skill(self, func_name, signature, spec, train_spec, retry_rounds=3, batch_k=4):
        """Parallel Wake Self-Play -> Sleep Intent Dreaming -> Rank-8 Episodic Distillation."""
        code, tries, pass1 = self.wake_self_discover(
            func_name, signature, spec, train_spec, retry_rounds=retry_rounds, batch_k=batch_k
        )
        if code is None:
            print(f"  [UNSOLVED] `{func_name}` did not pass train verifier in {tries} tries — skipped.", flush=True)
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
        eps, loss, vh, vt = self._train_slot(params, "episodic", ep_idx, pairs, epochs=32, lr=self.lr_episodic, verify_skills=[sk])
        for l in self.lora_layers:
            l.freeze_episodic(ep_idx)
        self.skills.append(sk)

        print(
            f"  [EPISODIC #{ep_idx}] `{func_name:<24}` try {tries:2d} (base@1={'Y' if pass1 else 'N'}) -> "
            f"{eps:2d} eps (loss={loss:.3f}, gen-gate={vh}/{vt}, tau={tau:.2f}) | LoRA: {self.total_lora_params():,}",
            flush=True,
        )
        return True, code, tries, pass1

    # --- GENERALIZATION-GATED PROCEDURAL CORTICAL MITOSIS (DEEP SLEEP) ---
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
                f"  [CODE LOBE #{lobe_idx} OK] Absorbed {len(assigned_skills):2d} skills in {eps}/{eff_budget} eps "
                f"(loss={loss:.3f}, gen-gate={vh}/{vt}) | {names[:4]}{'...' if len(names) > 4 else ''}",
                flush=True,
            )
            return

        # GENUINE GENERALIZATION-GATED SATURATION -> PROCEDURAL CORTICAL MITOSIS!
        self.mitosis_events += 1
        left, right = self._split_skills_2means(assigned_skills)
        for l in self.lora_layers:
            l.add_lobe()
        child_b = self.num_lobes() - 1

        print(
            f"  >>> [PROCEDURAL MITOSIS #{self.mitosis_events}] Code Lobe #{lobe_idx} SATURATED on {len(assigned_skills)} skills "
            f"(gen-gate={vh}/{vt}, loss={loss:.3f} after {eps}-ep budget)!\n"
            f"      Semantic 2-Means Split -> Lobe #{lobe_idx} ({len(left)} skills) + NEW Lobe #{child_b} ({len(right)} skills)",
            flush=True,
        )
        self._consolidate_lobe_recursive(lobe_idx, left, teacher_code_map, self.mitosis_child_epochs)
        self._consolidate_lobe_recursive(child_b, right, teacher_code_map, self.mitosis_child_epochs)

    def deep_sleep(self, wave_label):
        if not self.skills or self.num_episodic() == 0:
            return
        pre_ep = self.num_episodic()
        print(f"\n=== {wave_label}: PROCEDURAL DEEP SLEEP ({len(self.skills)} total skills, {pre_ep} new episodic) ===", flush=True)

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
        print(f"  [TEACHER SELF-REPLAY] Batched recall of {len(teacher_code_map)} executable skills from frozen LoRAs", flush=True)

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

        # Step 3: Consolidate ONLY touched lobes (untouched lobes stay 100% frozen -> +0.0% BWT!)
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
            f"({post_p:,} params vs {linear_p:,} linear -> {linear_p / max(1, post_p):.1f}x compression!)\n",
            flush=True,
        )

    # --- FAST BATCHED EVALUATORS (SEPARATE UNSEEN TEST PHRASING!) ---
    def eval_skills_spec_free_batch(self, tasks, spec_key="all_spec", force_owner=None):
        """
        Batched blind evaluation using a 6th completely UNSEEN phrasing
        (`Code the Python skill named ...` — never seen in training OR sleep gate!).
        Returns list of (passed, total, owner, code) aligned with `tasks`.
        """
        grouped = {}
        owners = []
        for idx, t in enumerate(tasks):
            q = f"Code the Python skill named {t['name']}."
            owner = force_owner if force_owner is not None else self.router.route_by_name(q, self.skills)[1]
            owners.append(owner)
            grouped.setdefault(owner, []).append((idx, q, t))

        results = [None] * len(tasks)
        for owner, items in grouped.items():
            prompts = [x[1] for x in items]
            names = [x[2]["name"] for x in items]
            codes = self.generate_code_batch(prompts, names, owner)
            for (orig_i, _, t), code in zip(items, codes):
                p, tot, _ = self.verify_skill_code(code, t["name"], t[spec_key])
                results[orig_i] = (p, tot, owner, code)
        return results

    def eval_skills_keyword_free_batch(self, queries, tasks, spec_key="all_spec"):
        """Batched keyword-free Semantic Intent Routing -> compressed lobe recall -> sandbox exec."""
        routed_info = []
        grouped = {}
        for idx, (q, t) in enumerate(zip(queries, tasks)):
            sk, owner, sc, bg, tau = self.router.route_by_intent(q, self.skills)
            hit = (sk is not None and sk["name"] == t["name"])
            got_name = sk["name"] if sk is not None else "ABSTAIN"
            routed_info.append((hit, got_name, owner, sc, bg, tau))
            if hit:
                grouped.setdefault(owner, []).append((idx, f"Code the Python skill named {sk['name']}.", t))

        exec_map = {}
        for owner, items in grouped.items():
            prompts = [x[1] for x in items]
            names = [x[2]["name"] for x in items]
            codes = self.generate_code_batch(prompts, names, owner)
            for (orig_i, _, t), code in zip(items, codes):
                p, tot, _ = self.verify_skill_code(code, t["name"], t[spec_key])
                exec_map[orig_i] = (p, tot)

        out = []
        for idx, t in enumerate(tasks):
            hit, got_name, owner, sc, bg, tau = routed_info[idx]
            p, tot = exec_map.get(idx, (0, _spec_total(t[spec_key])))
            out.append((hit, p, tot, got_name, owner, sc, bg, tau))
        return out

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
            f"[KestrelAgent v0.16] Saved compressed 3B semantic code brain -> {path} "
            f"({mb:.2f} MB | {len(self.skills)} skills in {self.num_lobes()} Rank-{self.lobe_rank} lobes)",
            flush=True,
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
            f"[KestrelAgent v0.16] Cold-loaded {n} frozen Rank-{self.lobe_rank} lobes "
            f"({len(self.skills)} skills, {self.total_lora_params():,} params)!",
            flush=True,
        )
