# Continual Learning Lab (`Kestrel` Series)

A pure-Python + CPU PyTorch continual learning research lab built from scratch—zero external RL frameworks (`gymnasium`, `stable-baselines3`, etc.) and zero GPU requirements.

This repository progresses from tabular/MLP grid-world forgetting experiments to **Kestrel**, a family of lightweight, label-free continual-control agents that adapt autonomously across non-stationary Newtonian cart-pole physics regimes (Moon, Earth, Jupiter) and silent actuator mutations.

---

## Core Research Progression

1. **Grid-World Baselines (`four_rooms*.py`)** — Demonstrated catastrophic forgetting across shifting room layouts, mitigated it via episodic replay, exposed replay poisoning under silent world mutations, and implemented surprise-gated selective forgetting.
2. **Labeled & Blind Continual Physics (`gravity_pole*.py`)** — Built a custom continuous-physics engine spanning 15× gravity and 25× mass shifts (Moon → Earth → Jupiter), then stripped away all planet labels using short proprioceptive history.
3. **Kestrel-2 (`kestrel_v2_fix.py`)** — Solved Frame-0 blind-probing ambiguity and stale-buffer shifts inside a **fixed-capacity brain** (`11,526` params) using a Split Pessimistic Hippocampus, scale-invariant felt mobility (`mob`), and a 1-frame surprise-gated sensory flush.
4. **Kestrel-3 (`kestrel_v3_grow.py`)** — Replaced replay memory entirely with **Autonomous Neurogenesis**: starts tiny (`5,638` params), monitors proprioceptive novelty, freezes mastered specialists, and spawns new neural modules on demand (`+0.0%` BWT by construction).
5. **Kestrel-4 (`kestrel_v4_recon.py`)** — Solved frozen-module rigidity by pairing each specialist with a `146`-parameter Forward World Model. Handles **both** novel physics (Neurogenesis) and silent mutations inside already-known worlds (inverted Earth thrusters) via **Selective In-Place Reconsolidation** with zero parameter bloat.

---

## Benchmark Results (Blind Shifting-Gravity Control)

All blind agents receive **zero planet labels** and are evaluated on the exact same 5-start suite across Moon ($g = 1.62$), Earth ($g = 9.81$), and Jupiter ($g = 24.80$) for up to `200` steps per episode.

| Agent | Continual Mechanism | Replay Buffer? | Parameters | Train Episodes | Moon | Earth | Jupiter | Final Avg | BWT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive DQN** | None (sequential training) | No | 11,238 (fixed) | — | — | — | — | 68.0% | -48.6% |
| **Blind v1** | Standard episodic replay | Yes | 11,238 (fixed) | — | 154.6 | 200.0 | 200.0 | 92.4% | -11.4% |
| **Kestrel-2** | Pessimistic probe replay + sensory flush | Yes | 11,526 (fixed) | 663 | **200.0** | **200.0** | **200.0** | **100.0%** | **+0.0%** |
| **Kestrel-3** | Autonomous neurogenesis (freeze & grow) | **No** | 5,638 → 16,914 | **463** | **200.0** | **200.0** | **200.0** | **100.0%** | **+0.0%** |
| **Kestrel-4** | Neurogenesis + World-Model reconsolidation | **No** | 5,784 → 17,352 | 480 (+161 recon) | **200.0** | **200.0** *(INV)* | **200.0** | **100.0%** | **+0.0%** *(unaffected)* |
| **Kestrel-5A** | Frozen BaseTrunk + Rank-4 LoRA neurogenesis + soft blend | **No** | **5,638 → 8,130** *(51.9% smaller)* | 460 | **200.0** | **194.6** | **200.0** | **99.1%** *(+197.8 zero-shot Mars)* | -1.1% |

### Phase 4 Stress Test: Silent World Mutation (`Kestrel-4`)
After mastering normal Moon, Earth, and Jupiter (`200.0/200` each), Earth's thrusters silently invert polarity (`+F` pushes left, `-F` pushes right) while gravity and mass stay unchanged:
* **Frozen Kestrel-3 baseline on `EARTH(INV)`:** `12.8 / 200` (catastrophic failure; frozen module cannot adapt)
* **Kestrel-4 Detection:** Routed to Specialist `#1` via known Earth inertia (`mob = -0.01`), flagged World-Model prediction error spike (`0.61 > 0.28`), and selectively rewired `#1` in-place while keeping Moon (`#0`) and Jupiter (`#2`) frozen.
* **Post-Reconsolidation:** `MOON(NRM): 200.0/200` | `EARTH(INV): 200.0/200` | `JUPITER(NRM): 200.0/200` (`17,352` params — **zero bloat**).
* **Blind Mid-Flight Survival:** Cleared `MOON(NRM) → EARTH(INV) → JUPITER(NRM)` for `200/200` steps without labels.

---

## Key Architectural Mechanisms

* **Scale-Invariant Felt Mobility (`mob`):** $\text{clip}\!\left(\frac{1}{2}\ln\frac{|a_x| + 0.5}{|F| + 0.5},\, -1.5,\, 1.5\right)$ isolates inertial regimes independently of thrust magnitude (self-discovered centroids: Moon $\approx +0.74$, Earth $\approx -0.02$, Jupiter $\approx -0.69$).
* **Pessimistic Probe Replay (`Kestrel-2`):** Separates unprobed Step-0 states from post-probe physics states and penalizes Q-value overestimation $4\times$ harder than underestimation, causing emergent gentle `+2.0N` blind probing on Step 0 before snapping to planet-specific thrust on Step 1.
* **Surprise-Gated Sensory Flush:** Evicts stale pre-shift history frames in 1 step (`0.02s`) whenever felt mobility jumps abruptly (`> 0.55`).
* **Two-Stage Structural Adaptation (`Kestrel-4`):** Uses inertial distance (`mob`) to distinguish *new regimes* (triggering neurogenesis) from *mutated known regimes* (routed to existing frozen specialists, where sustained Forward World-Model L1 error triggers selective in-place reconsolidation).

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `four_rooms.py`, `four_rooms_cl.py` | Four-Rooms grid-world baseline & episodic replay retention |
| `four_rooms_break.py`, `four_rooms_fix.py` | Silent world shift replay poisoning & surprise-gated selective forgetting |
| `gravity_pole.py`, `gravity_agent.pt` | Labeled shifting-gravity cart-pole physics & trained agent |
| `gravity_pole_blind.py`, `gravity_agent_blind.pt` | Blind v1 proprioceptive agent (no planet labels) |
| `kestrel_v2_fix.py`, `kestrel_v2_blind.pt` | **Kestrel-2:** 100% blind fixed-brain agent with pessimistic probe replay & sensory flush |
| `kestrel_v3_grow.py`, `kestrel_v3_growing.pt` | **Kestrel-3:** 100% blind growing modular brain via autonomous neurogenesis |
| `kestrel_v4_recon.py`, `kestrel_v4_recon.pt` | **Kestrel-4:** Neurogenesis + Forward World-Model selective reconsolidation |
| `kestrel_v5_lora.py`, `kestrel_v5_lora.pt` | **Kestrel-5A:** Shared BaseTrunk + Rank-4 LoRA adapters (8,130 params) with zero-shot Mars transfer |
| `kestrel_chat.py` | Split-brain conversational CLI pairing Kestrel-5A's PyTorch motor brain with a Gemini/Ollama voice box |
---

## Quickstart

Requires Python 3.10+ and CPU PyTorch (`pip install torch`):

```bash
git clone [https://github.com/zodak999/continual-learning-lab.git](https://github.com/zodak999/continual-learning-lab.git)
cd continual-learning-lab

# Fixed-capacity blind continual learning (100% / +0.0% BWT)
python kestrel_v2_fix.py

# Autonomous neurogenesis without replay (100% / +0.0% BWT)
python kestrel_v3_grow.py

# Neurogenesis + silent inverted-thruster reconsolidation
python kestrel_v4_recon.py
