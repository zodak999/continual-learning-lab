# Kestrel (`v0.24.1`)

**Portable, erasable, continual weight memory and recursive skill composition for open-weight LLMs — without prompt stuffing or catastrophic forgetting.**

[![Live Workbench](https://img.shields.io/badge/Live_Workbench-kestrel--agent--one.vercel.app-F59E0B?style=flat-square)](https://kestrel-agent-one.vercel.app)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=flat-square)](LICENSE)

Frozen weights are a hard ceiling for autonomous agents. Prompt-RAG fakes memory by stuffing text chunks into every forward pass; standard fine-tuning suffers from catastrophic forgetting and cannot surgically erase a single learned fact.

**Kestrel** attaches a modular, dual-timescale LoRA cortex to open-weight transformers (`Qwen`, `Gemma`, `Llama`-style backbones) so agents acquire new facts, compile and recursively compose verified Python skills (`FACT → CODE → CODE`), compress knowledge **100×+** during Deep Sleep into a single **~27 MB portable `.pt` brain**, and scrub specific memories from weights via `/forget`.

---

## Verified Benchmarks (4-Bit NF4, Single Consumer GPU)

| Backbone | Scale | GPU | Verified Result | Architecture Note |
| :--- | :---: | :--- | :--- | :--- |
| **`Qwen/Qwen3-14B`** | 14.8B | NVIDIA L4 | **98.0% blind recall (49/50)** · **108.0× compression** (`54 items` in `27.72 MB` `.pt`) · `10.46 GB` peak VRAM | `1 Fact Lobe + 1 Code Lobe`, zero mitosis, recursive `FACT → CODE → CODE` |
| **`Qwen/Qwen2.5-7B-Instruct`** | 7.6B | NVIDIA T4 | **98.0% blind recall (49/50)** · **66.7× compression** (`18.78 MB` `.pt`) · `7.35 GB` peak VRAM | Autonomous Wave-2 2-Means Fact Lobe Mitosis (`2F · 1C`) |
| **`google/gemma-4-12B-it`** | 12B | NVIDIA L4 | **3/3 blind recall** · `8.08 GB` peak VRAM | Auto-detected multimodal text trunk + Neural Intent Gate |
| **`Qwen/Qwen3-8B`** | 8.2B | T4 / L4 | Verified online learning + Deep Sleep + `/forget` | Model-agnostic LoRA wrap |
| **`google/gemma-4-E4B-it`** | E4B | T4 / L4 | Verified online learning + Deep Sleep | Edge-class multimodal trunk |

* **10.9× Faster Deep Sleep Verification (`v0.24.0`):** Batched left-padded weight recall (`bs=8`) with AST early-stop verifies all 24 compressed Python skills on `Qwen3-14B` in **17.2 s** (`24/24` valid) vs. `~187 s` serial.
* **Sub-2 ms Intent Routing:** Hidden-state `NeuralIntentGate` classifies turns in `1–2 ms` with interrogative write-guards that prevent questions from corrupting stored facts.

### 3-Tier Compounding Capability Benchmark (`Qwen3-14B`, Zero Prompt-Stuffing)

Evaluated on a proprietary aerospace dynamics & telemetry domain (*Kestrel-Aero v2*) absent from pretraining data. Kestrel learns Tier-1 primitives, composes Tier-2 subsystems (`CODE → CODE`), runs Deep Sleep, wipes RAM, cold-reloads from a **`9.2 MB` `.pt` brain** (`44.0×` compression in `1` Code Lobe), and solves up to **Depth-3** Tier-3 mission tasks (up to **6 transitive helpers** recalled directly from weights):

| Evaluation Tier | Frozen `Qwen3-14B` (Zero-Shot) | Kestrel `v0.24.0` (Cold-Reloaded `.pt`) |
| :--- | :---: | :---: |
| **Tier 1:** 4 Proprietary Primitives | — | **4/4 (100%)** |
| **Tier 2:** 3 Composed Subsystems (Depth-1 `CODE→CODE`) | 0/3 (0%) | **3/3 (100%)** |
| **Tier 3:** 4 Mission Tasks (Up to Depth-3, 6 Transitive Helpers) | 0/4 (0%) | **4/4 (100%)** |

<img width="3060" height="1739" alt="compounding_3tier_qwen3_14b" src="https://github.com/user-attachments/assets/46457e98-e4c7-4619-84d3-679a365191ef" />


---

## Architecture

1. **Neural Intent Gate (`kestrel/gate.py`):** 5-way linear probe over mid-layer hidden states routes `CHAT`, `TEACH_FACT`, `CORRECT_FACT`, `TEACH_SKILL`, and `FORGET_MEMORY` with zero text decoding overhead.
2. **Online Episodic Plasticity (`kestrel/lora.py`):** New facts and AST-sandbox-verified Python functions are written into Rank-8 episodic LoRA slots (`0.035%` of base parameters) with generation-gated early stopping.
3. **Recursive Skill Composition (`kestrel/brain.py`, `kestrel/sandbox.py`):** `solve_and_learn_recursive()` diagnoses missing helper primitives, learns and verifies them into weights, tracks `CODE → CODE` AST dependencies across Deep Sleep and cold-reloads, and bridges `FACT → CODE → CODE` at inference time.
4. **Deep Sleep & Autonomous Mitosis:** Batched self-replay distillation folds episodic slots into Rank-2 domain lobes (`~108×` compression). When a lobe saturates, 2-means semantic splitting automatically triggers lobe mitosis.
5. **Surgical Weight-Level Unlearning (`/forget`):** Resets the target lobe's LoRA weights and replays only surviving siblings—permanently erasing target memories without degrading unrelated skills or facts.

---

## 5-Line Developer Quickstart

```bash
pip install "git+https://github.com/zodak999/continual-learning-lab.git#egg=kestrel-agent[all]"
```

```python
from kestrel import KestrelBrain

brain = KestrelBrain("Qwen/Qwen3-14B", checkpoint_path="agent.pt", load_in_4bit=True)
brain.chat("Remember that the MCU thermal ceiling is 85C.")
brain.solve_and_learn_recursive(
    "thermal_margin_f",
    "def thermal_margin_f(curr_c, max_c):",
    "Convert curr_c and max_c to Fahrenheit and return round(max_f - curr_f, 2).",
)
brain.deep_sleep()   # Compresses into Rank-2 Lobes and saves portable agent.pt
```

See [`examples/quickstart.py`](examples/quickstart.py) for the complete cold-reload and `/forget` walkthrough.

---

## OpenAI-Compatible API, Developer Workbench & Serverless Deployment

* **Live Developer Workbench:** Open [kestrel-agent-one.vercel.app](https://kestrel-agent-one.vercel.app) for Console + Trace Inspector, **Cortex IDE** (inspect live Code Lobes & AST dependencies), Autonomous Skill Decomposer, and workspace themes.
* **Non-Blocking Async Job API (`kestrel_server.py`):** Exposes `/v1/chat/completions` (OpenAI SDK drop-in), `/v1/kestrel/jobs/{chat,decompose,sleep,forget}` for proxy-timeout-proof GPU tasks, `/v1/kestrel/skill/{name}`, and `/v1/kestrel/export` (`.pt` download).
* **Scale-to-Zero GPU Deployment (`modal_app.py`):** Ready for Modal's Starter tier ($0/mo + $30/mo free compute credits, $0 idle cost via `scaledown_window=300`):

```bash
pip install modal && modal setup && modal deploy modal_app.py
```

---

## Roadmap

- [x] Model-agnostic 4-bit NF4 LoRA cortex (`Qwen2.5`, `Qwen3`, `Gemma 4`)
- [x] 50-item continual scaling (`98.0%` blind recall, `108×` compression, autonomous mitosis)
- [x] Multi-lobe `FACT → CODE → CODE` composition & autonomous problem decomposition
- [x] 3-tier Depth-3 compounding capability proof (`0% → 100%` across Tiers 2 & 3, 6 transitive helpers)
- [x] Batched Deep Sleep verification (`10.9×` speedup) & Developer Workbench UI
- [ ] Fused FP8 / AWQ-Marlin + multi-LoRA (Punica/S-LoRA) serving kernels for `<500 ms` real-time inference
- [ ] Multi-lobe weight blending for simultaneous cross-domain reasoning
