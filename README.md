# Continual Learning Lab (`Kestrel` Series)

A pure-Python + CPU PyTorch continual learning research lab built from scratch—zero external RL frameworks (`gymnasium`, `stable-baselines3`, etc.) and zero GPU requirements.

This repository tracks a step-by-step progression from grid-world catastrophic forgetting experiments to **Kestrel**, a family of ultra-compact, label-free continual-control agents spanning **1D shifting-gravity Cart-Pole** and a **6D rigid-body 2D Thruster Lander** with simultaneous gravity, mass, crosswind, and silent actuator mutations.

---

## Core Research Progression

1. **Grid-World Baselines (`four_rooms*.py`)** — Demonstrated catastrophic forgetting across shifting room layouts, mitigated it via episodic replay, exposed replay poisoning under silent world mutations, and implemented surprise-gated selective forgetting.
2. **Labeled & Blind Continual Physics (`gravity_pole*.py`)** — Built a custom continuous-physics engine spanning 15× gravity and 25× mass shifts (Moon → Earth → Jupiter), then removed all planet labels using short proprioceptive history.
3. **Kestrel-2 (`kestrel_v2_fix.py`)** — Solved Frame-0 blind-probing ambiguity and stale-buffer shifts inside a **fixed-capacity brain** (`11,526` params) using a Split Pessimistic Hippocampus, scale-invariant felt mobility (`mob`), and a 1-frame surprise-gated sensory flush.
4. **Kestrel-3 (`kestrel_v3_grow.py`)** — Replaced replay memory entirely with **Autonomous Neurogenesis**: starts tiny (`5,638` params), monitors proprioceptive novelty, freezes mastered specialists, and spawns new neural modules on demand (`+0.0%` BWT by construction).
5. **Kestrel-4 (`kestrel_v4_recon.py`)** — Solved frozen-module rigidity by pairing each specialist with a `146`-parameter Forward World Model. Handles **both** novel physics (Neurogenesis) and silent mutations inside already-known worlds (inverted Earth thrusters) via **Selective In-Place Reconsolidation** with zero parameter bloat.
6. **Kestrel-5A (`kestrel_v5_lora.py`) & Split-Brain CLI (`kestrel_chat.py`)** — Eliminated linear parameter growth by freezing one shared `5,638`-param BaseTrunk and spawning tiny **Rank-4 LoRA adapters** (`+1,246` params/world — 51.9% smaller than Kestrel-3), achieving **zero-shot transfer to unseen Mars** via soft-blended routing, plus an interactive split-brain CLI pairing Kestrel's motor brain with an LLM voice box (Gemini/Ollama).
7. **Kestrel-5B (`kestrel_v5b_mpc.py`)** — Replaced model-free Q-learning entirely with **Continual Forward World Models + Batched Online MPC** (`1,250` params/world, `3,750` total — 78.4% smaller than Kestrel-4). Cut training episodes **16×** (`480 → 30`), cut inverted-Earth reconsolidation **20×** (`161 → 8` eps), and achieved **100.0% zero-shot Mars** via blended physics imagination.
8. **Kestrel-6 (`kestrel_v6_lander.py`)** — Graduated to a **2D Spacecraft Thruster Lander** (`x, y, vx, vy, θ, ω`) with simultaneous gravity, mass, and hidden crosswinds (`Lunar Calm`, `Mars Gale`, `Titan Storm`, unseen `Europa Gust`). Deleted hand-crafted `felt_mobility` completely in favor of **Pure Free-Energy (3D acceleration prediction-error) Neurogenesis & Soft Routing** (`4,233` params total).

---

## Benchmark 1: Blind 1D Shifting-Gravity Cart-Pole

All blind agents receive **zero planet labels** and are evaluated on the exact same 5-start suite across Moon ($g = 1.62$), Earth ($g = 9.81$), Jupiter ($g = 24.80$), and unseen Mars ($g = 3.71$) for up to `200` steps per episode.

| Agent | Continual Mechanism | Replay? | Parameters | Train Episodes | Moon | Earth | Jupiter | Zero-Shot Mars | Final Avg | BWT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive DQN** | Sequential training (no protection) | No | 11,238 (fixed) | — | — | — | — | — | 68.0% | -48.6% |
| **Blind v1** | Standard episodic replay | Yes | 11,238 (fixed) | — | 154.6 | 200.0 | 200.0 | — | 92.4% | -11.4% |
| **Kestrel-2** | Pessimistic probe replay + sensory flush | Yes | 11,526 (fixed) | 663 | **200.0** | **200.0** | **200.0** | — | **100.0%** | **+0.0%** |
| **Kestrel-3** | Autonomous neurogenesis (freeze & grow) | **No** | 5,638 → 16,914 | 463 | **200.0** | **200.0** | **200.0** | — | **100.0%** | **+0.0%** |
| **Kestrel-4** | Neurogenesis + World-Model reconsolidation | **No** | 5,784 → 17,352 | 480 (+161 recon) | **200.0** | **200.0** *(INV)* | **200.0** | — | **100.0%** | **+0.0%** *(unaffected)* |
| **Kestrel-5A** | Frozen BaseTrunk + Rank-4 LoRA + soft blend | **No** | 5,638 → 8,130 | 460 | **200.0** | 194.6 | **200.0** | **197.8** | 99.1% | -1.1% |
| **Kestrel-5B** | Continual World-Model Online MPC (no Q-net) | **No** | **1,250 → 3,750** | **30 (+8 recon)** | **200.0** | **200.0** *(INV)* | **200.0** | **200.0** | **100.0%** | **+0.0%** *(unaffected)* |

### Silent World Mutation Stress Test (`EARTH(INV)`)
After mastering Moon, Earth, and Jupiter (`200.0/200` each), Earth's thrusters silently invert polarity while gravity and mass remain identical:
* **Frozen baseline on `EARTH(INV)`:** `8.0–12.8 / 200` (catastrophic crash)
* **Kestrel-4 (Model-Free Reconsolidation):** Detected World-Model surprise (`0.61 > 0.28`), selectively rewired Specialist `#1` in-place in **`161` episodes** (`17,352` params, zero bloat) → `200.0/200` across all worlds.
* **Kestrel-5B (World-Model MPC Reconsolidation):** Detected surprise (`2.09 > 0.25`), selectively rewired WM `#1` in-place in just **`8` episodes (`310` steps)** (`3,750` params, zero bloat) → `200.0/200` across all worlds, surviving blind `MOON(NRM) → EARTH(INV) → JUPITER(NRM)` finishing at `+0.0°`.

---

## Benchmark 2: Blind 2D Spacecraft Thruster Lander (`Kestrel-6`)

6D continuous state `(x, y, vx, vy, θ, ω)`, 9 discrete main-throttle × RCS combinations, and simultaneous changes in gravity, mass, and horizontal crosswind—with **zero labels and zero hand-engineered physics features**:

| Regime | Gravity ($g$) | Mass ($m$) | Crosswind ($w_x$) | Training Episodes | 4-Drop Landing Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Lunar Calm** | `2.00` | `1.00` | `0.00` | 7 eps (`482` steps) | **4/4 (100%)** |
| **Mars Gale** | `5.50` | `1.00` | `+1.80` | 14 eps (`1,198` steps) | 2/4 (50%) |
| **Titan Storm** | `10.50` | `1.20` | `-2.80` | 7 eps (`254` steps) | **4/4 (100%)** |
| **Europa Gust *(Unseen)*** | `3.75` | `1.00` | `+0.90` | **0 eps (Zero-Shot)** | **4/4 (100%)** *(L:39% / M:61%)* |

* **Total Parameters:** `4,233` (`3` 2D World Models × `1,411` params each) | **BWT:** `+0.0%` | **CPU Wall Time:** `229.6s`
* **Live Zero-Shot Europa Touchdown:** Step 83 | `x = +0.75m` (pad `±2.6m`) | `vx = +0.03`, `vy = -1.54` | `angle = -0.3°`
* **Live Mid-Descent 3-Storm Shift (`Lunar Calm → Mars Gale → Titan Storm`):** Switched autonomously to `T:100%` mid-air and landed at Step 84 | `x = -1.06m` | `angle = +3.7°`
## Benchmark 3: Cognitive Continual Intelligence (`Kestrel-7A` & `Kestrel-7B`)

Ported Kestrel's two-stage surprise architecture out of physics and into both **persistent cross-session memory** and **real foundation-model weights (`Qwen2.5-0.5B-Instruct`, 494M params)**:

| Agent | Substrate | Mechanism | Added Capacity | Pre-Mutation | Silent Mutation Recovery | Final Accuracy | BWT |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Kestrel-7A** | Local CPU (pure Python) | Persistent JSON memory graph + belief reconsolidation | 12 belief nodes | 12/12 | Rewired 2/2 flipped OPS facts in-place (zero bloat) | **100.0%** | **+0.0%** |
| **Kestrel-7B** | `Qwen2.5-0.5B-Instruct` (T4 GPU, 65.3s) | Pure-PyTorch Rank-8 LoRA neurogenesis + NLL Free-Energy reconsolidation | +540,672 / expert (0.11% of base) | 12/12 *(base was 0/12)* | `NLL=5.90` rewired Expert `#1` in-place (0/4 → 4/4) | **100.0%** | **+0.0%** |
| **Kestrel-8** | `Qwen2.5-0.5B-Instruct` (T4 GPU, 30.0s) | Wake–Sleep CLS + Paraphrase Dreaming + Base Abstention Gate (`#-1`) + `6.28 MB` Cold-Boot Persistence | +540,672 / expert (`8.37 MB` for 4 worlds) | 11/12 unseen paraphrases | Partial 2/4 flip (`mean=3.01, max=7.29`) rewired `#1` in 9 epochs | **83.3%** *(unseen)* / **100%** *(general)* | **+0.0%** |
| **Kestrel-9A** | `Qwen2.5-0.5B-Instruct` (T4 GPU, 43.4s) | Dynamic Mid-Sentence LoRA Switching (`q/k/v/o` Rank-8) vs. Static/Additive Ablation | +1,081,344 / expert (`3.24M` total) | 0/6 (Base, Static Top-1 & Naive Sum) | Zero-shot 2-world (`5/6`) + live 3-expert switch (`#0 → #1 → #2`) | **83.3%** *(2-hop)* / **100%** *(general)* | **+0.0%** |
| **Kestrel-9B** | `Qwen2.5-0.5B-Instruct` (T4 GPU, 104.9s) | Procedural Skill Neurogenesis + ASCII-Centered Signatures + Silent Rule Reconsolidation | +1,081,344 / skill (`3.24M` total) | `0/18` base → `13/18` pre-mutation | `VEXA` rule flip (`NLL=8.48`) rewired Skill `#1` in 8 epochs | **88.9%** *(unseen inputs)* / **100%** *(general)* | **+0.0%** |
| **Kestrel-10A** | `Qwen2.5-0.5B-Instruct` (T4 GPU, 79.4s) | Unified Wake–Sleep Fact+Skill Brain + Mid-Sentence Fact→Skill Switch + Peak-Token Surprise (`12.03`) + `16.77 MB` Cold Reload | +1,081,344 / expert (`4.33M` total, 4 experts) | `0/4` Base & Kestrel-8 → `3/4` pre-mutation | `VALKYRIE` `(7,4→4,9)` rewired `#1` in 7 epochs; frozen skills auto-adapted (`4/4`) | **100.0%** *(post-mut & reload)* / **100%** *(general)* | **+0.0%** |
| **Kestrel-10B** | `Qwen2.5-0.5B-Instruct` (T4 GPU, 178.5s) | Verifiable Self-Teaching (Python Sandbox Free Energy + Wake Self-Play + Sleep Self-Verification Gate; 0 human code) | +1,081,344 / skill (`3.24M` total, 3 skills) | `0/15` base → `15/15` pre-mutation | `braid` spec flip (`Free Energy=1.00`) self-rediscovered in 2 tries, rewired `#1` | **100.0%** *(15/15 hidden spec-free)* / **100%** *(general)* | **+0.0%** |
| **Kestrel-11A** | `Qwen2.5-0.5B-Instruct` (T4 GPU, 191.2s) | 2-Wave Deep-Sleep Self-Distillation + Episodic Pruning (6 worlds → 1 fixed Rank-8 Neocortex; 0 raw labels) | **`1.08M` fixed (`4.31 MB`)** — **6.0× compression (`-83.3%`)** | `3/16` Naive LoRA Avg → `16/16` Wave-1 Neocortex | Wave-2 re-distilled Neocortex + 2 new worlds into same `1.08M` slot (`0/24 → 24/24` reload) | **100.0%** *(24/24)* / **100%** *(general)* | **+0.0%** |
| **Kestrel-11B** | `Qwen2.5-0.5B-Instruct` (`KestrelEngine`, T4, 192.8s) | Model-Agnostic `KestrelEngine` + AST-Verified Hierarchical Self-Teaching (`crimp` + `glint` → `pylon`) | `3.24M` (`12.57 MB` cold reload; zero bloat on recon) | `0/15` base → `15/15` pre-mutation | Tier-1 `glint` flip (`even*2 → odd*3`) auto-updated frozen Tier-2 `pylon` (`1/5 → 5/5`, 0 retrain) | **100.0%** *(15/15 hidden)* / **100%** *(general)* | **+0.0%** |
---
## Benchmark 4: Scaling & Autonomous Continual Agency (`Kestrel-12A` & `Kestrel-12B`)

Scaled Kestrel's frozen foundation model 3× to **`Qwen2.5-1.5B-Instruct` (1.54B params)**, solving unbounded memory growth via **Cortical Mitosis** and unifying all continual subsystems into `KestrelEngine v2`:

| Agent | Substrate | Mechanism | Footprint / Compression | Key Stress Test | Final Score | BWT & Abstention |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: |
| **Kestrel-12A** | `Qwen2.5-1.5B-Instruct` (T4, 232.4s) | 4-Wave Deep Sleep + **Cortical Mitosis** (Rank-4 episodic → Rank-1 lobes split via Spherical 2-Means on saturation) | **`544k` params (`2.84 MB`)** — **12.0× compression** vs. `6.54M` linear | 12 interfering worlds (`48` facts), 3 automatic mitosis splits, cold reload (`0/48 → 47/48`) | **97.9%** *(47/48)* | **+0.0%** Wave-1 BWT · `4/4` Base abstention |
| **Kestrel-12B** | `Qwen2.5-1.5B-Instruct` (`KestrelEngine v2`, T4, 202.0s) | Unified Deep-Sleep Neocortex + Hippocampal Override Patch (`peak_tok=18.50`) + Hierarchical Self-Taught Python Tools | `8.72M` params (`33.66 MB` brain; 0 bloat on recon) | Live double mutation (Neocortex fact patch + Tier-1 `glint` flip) feeding frozen Tier-2 `pylon` + cold reload | **100.0%** *(all pipelines)* | **+0.0%** BWT · `4/4` Base abstention |
---
## Benchmark 5: Semantic Intent & Autonomous Self-Invention (`Kestrel-13A` & `Kestrel-13B`)

Eliminated keyword-trigger routing and hand-written dependency lists on **`Qwen2.5-1.5B-Instruct`** via late-layer semantic intent manifolds, Live Execution Type-Flow, and self-consistent Skill-Gap invention:

| Agent | Substrate | Mechanism | Footprint | Key Stress Test | Final Score | BWT & Abstention |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: |
| **Kestrel-13A** | `Qwen2.5-1.5B-Instruct` (T4, 154.8s) | Centered Deep Hidden-State Intent Router + Sleep Intent Dreaming + Dual Weight/Intent Reconsolidation | `8.72M` (`34.12 MB`, 4 skills; 0 bloat) | 12 completely keyword-free queries (`0/12` legacy surface router) + `braid` rule/intent shift + cold reload | **100.0%** *(12/12)* | **+0.0%** BWT · `4/4` Base abstention |
| **Kestrel-13B** | `Qwen2.5-1.5B-Instruct` (`KestrelEngine v3`, T4, 187.4s) | 1-Shot Goal Planner + Semantic Reuse + Live Type-Flow + 7/7 Self-Consistency Skill-Gap Invention | `15.25M` (`59.50 MB`, 7 skills; 0 bloat) | 3 goals with 0 `deps`: reused `crimp`+`glint`, self-invented & reused `auto_skill_1`, `glint` mutation ripple + reload | **100.0%** *(15/15)* | **+0.0%** BWT · `4/4` Base abstention |
---
## Benchmark 6: `kestrel-cl` Package & External MBPP Validation (`Kestrel-14A` & `Kestrel-14B`)

Refactored Kestrel into an installable pure-PyTorch package (`kestrel-cl` / `pyproject.toml`) with micro-batched Deep-Sleep gradient accumulation and validated it against an external continual coding stream (**`google-research-datasets/mbpp`**, sanitized test split) on **`Qwen2.5-1.5B-Instruct`**:

| Agent | Benchmark | Footprint / Compression | Baseline Comparison | Final Spec-Free Score | BWT & Abstention |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **Kestrel-14A** | 3-wave custom coding stream (`8` self-taught skills, 40 hidden tests) | **`272k` params (`1.33 MB`)** — **32.0×** vs. `8.72M` linear | Bare Base spec-free: `10/40` | **90.0%** *(36/40 · Reload: 36/40)* | **+0.0%** Wave-1 BWT · `4/4` Base abstention |
| **Kestrel-14B** | External **MBPP** (`sanitized/test`, 8 tasks, 0 ref code shown) | **`272k` params (`1.32 MB`)** — **32.0×** vs. `8.72M` linear | Base Spec-Free: `1/8` · Base Full-Prompt Pass@1: `5/8` | **100.0%** *(8/8 all asserts & unseen hidden · Reload: 8/8)* | **+0.0%** Wave-1 BWT · `4/4` Base abstention |
---
## Benchmark 7: Unified `kestrel-cl v0.15.0` — 24-Task External MBPP Scale & 168× Compression (`Kestrel-15`)

Unified `SemanticIntentRouter` into `kestrel-cl v0.15.0` with left-padded batched verification and streamed **24 external MBPP tasks** (`google-research-datasets/mbpp`, sanitized/test, 6 waves, 0 reference code shown) into **`Rank-1` Cortical Code Lobes (`136,192` params = `0.0088%` of `Qwen2.5-1.5B-Instruct`)**:

| Metric | Frozen 1.5B Base | Kestrel-15 (`kestrel-cl v0.15.0`) |
| :--- | :---: | :---: |
| **Spec-Free Unseen-Phrasing Recall** | `2/24` (8.3%) | **`19/21` (90.5%)** *(cold reload: `19/21` from `3.05 MB`)* |
| **Full-Prompt Pass@1 vs. Wake Self-Play** | `13/24` (54.2%) | **`21/24` (87.5%)** *(100% unseen hidden-assert generalization)* |
| **Keyword-Free Semantic Intent Routing** | — | **`21/21` (100.0%)** *(end-to-end exec: `19/21`)* |
| **Compression & Forgetting** | — | **`168.0×` compression** (`136k` vs. `22.88M` linear) · **`+0.0%` Wave-1 BWT** · **`4/4` Base abstention** |
---
## Benchmark 8: 3B Scaling & Emergent Generalization-Gated Mitosis — 48 External MBPP Tasks (`Kestrel-16`)

Scaled `kestrel-cl v0.16.0` to **`Qwen2.5-3B-Instruct` (`3.09B` params, `bfloat16` on L4)** with parallel batched Wake Self-Play and a **Held-Out Generalization Mitosis Gate** across **48 external MBPP tasks (8 waves, 0 reference code shown)**:

| Metric | Frozen 3B Base | Kestrel-16 (`kestrel-cl v0.16.0`) |
| :--- | :---: | :--- |
| **Spec-Free Unseen-Phrasing Recall** | `16/48` (33.3%) | **`38/42` (90.5%)** *(Waves 1–5: `25/25` = **100%** at `200×` compression · Cold reload: `38/42` from `8.26 MB`)* |
| **Full-Prompt Pass@1 vs. Parallel Wake Self-Play** | `29/48` (60.4%) | **`41/48` (85.4%)** unseen hidden generalization (`42/48` solved train) |
| **Emergent Procedural Cortical Mitosis** | — | **1 unsupervised split** @ Wave 6 → **2 Rank-1 Lobes** (`Lobe #0`: Math/Geometry, `Lobe #1`: Lists/Strings) |
| **Semantic Routing, Compression & Forgetting** | — | **`37/42` (88.1%)** keyword-free · **`168.0×` compression** (`460k` vs. `77.4M` linear) · **`+0.0%` Wave-1 BWT** · **`4/4` Base abstention** |
---
## Repository Structure

| File | Description |
| :--- | :--- |
| `four_rooms*.py` | Four-Rooms grid-world baselines, replay retention, replay poisoning & surprise-gated forgetting |
| `gravity_pole*.py`, `gravity_agent*.pt` | Labeled & blind v1 shifting-gravity Cart-Pole baselines |
| `kestrel_v2_fix.py`, `kestrel_v2_blind.pt` | **Kestrel-2:** Fixed-brain (`11,526` params) pessimistic probe replay & 1-frame sensory flush |
| `kestrel_v3_grow.py`, `kestrel_v3_growing.pt` | **Kestrel-3:** Autonomous neurogenesis (`16,914` params, zero replay) |
| `kestrel_v4_recon.py`, `kestrel_v4_recon.pt` | **Kestrel-4:** Neurogenesis + Forward World-Model selective in-place reconsolidation |
| `kestrel_v5_lora.py`, `kestrel_v5_lora.pt` | **Kestrel-5A:** Shared BaseTrunk + Rank-4 LoRA adapters (`8,130` params) & zero-shot Mars |
| `kestrel_chat.py` | Split-brain conversational CLI pairing Kestrel-5A's motor brain with a Gemini/Ollama voice box |
| `kestrel_v5b_mpc.py`, `kestrel_v5b_mpc.pt` | **Kestrel-5B:** Continual World-Model Online MPC (`3,750` params, 100% zero-shot Mars, 8-ep recon) |
| `kestrel_v6_lander.py`, `kestrel_v6_lander.pt` | **Kestrel-6:** 2D Thruster Lander with pure Free-Energy Neurogenesis (`4,233` params) & zero-shot Europa |

---

## Quickstart

Requires Python 3.10+ and CPU PyTorch (`pip install torch`):

```bash
git clone [https://github.com/zodak999/continual-learning-lab.git](https://github.com/zodak999/continual-learning-lab.git)
cd continual-learning-lab

# Continual World-Model MPC on 1D Cart-Pole (3,750 params, 100% + 8-ep reconsolidation)
python kestrel_v5b_mpc.py

# Pure Free-Energy 2D Spacecraft Lander (4,233 params, zero-shot Europa + 3-storm shift)
python kestrel_v6_lander.py

# Talk to Kestrel-5A via the Split-Brain CLI (optional: set GEMINI_API_KEY or run Ollama)
python kestrel_chat.py
