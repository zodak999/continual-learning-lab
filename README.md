# Continual Learning Lab

A lightweight, pure-Python + CPU PyTorch testbed for studying **catastrophic forgetting**, **selective memory reconsolidation**, and **task-free (blind) continual adaptation** in interactive environments—built from scratch with zero external RL libraries or cloud GPUs.

## Core Thesis
Modern neural networks achieve high performance on static distributions but rapidly overwrite prior capabilities under sequential, non-stationary streams. This repository benchmarks small Q-networks paired with a bounded **digital hippocampus** (compressed value-snapshot replay + offline sleep consolidation) across progressively harder non-stationary regimes:

1. **Discrete Multi-Room Navigation (`FourRoomsEnv`)** — Catastrophic forgetting baseline, bounded replay, and stale-memory sabotage under sudden world shifts.
2. **Continuous Newtonian Physics (`ShiftingGravityEnv`)** — Real coupled cart-pole dynamics sequentially shifting across **Moon** ($g=1.62$), **Earth** ($g=9.81$), and **Jupiter** ($g=24.80$) mass/gravity regimes.
3. **Blind Continuous Physics (`BlindGravityEnv`)** — Removes all task/planet labels. The agent infers gravity purely from a 3-step proprioceptive history of `(applied force, felt cart acceleration, felt pole acceleration)` and survives silent mid-flight gravity swaps.

---

## Experimental Results

All experiments ran sequentially on a consumer laptop CPU (Intel i5-1135G7, 8 GB RAM, CPU-only PyTorch).  
**BWT (Backward Transfer)** measures how much earlier tasks degraded after training on later tasks (`0%` = zero forgetting; strongly negative = catastrophic forgetting).

### 1. Discrete Navigation — Four Rooms (4,868 params)
| Method | Script | Final Avg Accuracy | Backward Transfer (BWT) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Naive Sequential DQN | `four_rooms.py` | 29.2% | -94.4% | Overwrites all prior rooms |
| Hippocampus + Sleep (48 snapshots) | `four_rooms_cl.py` | **100.0%** | **+0.0%** | Retains all 4 rooms & generalizes to unseen states |
| Starved Hippocampus (8 snapshots / 2 per room) | `four_rooms_break.py` | **100.0%** | **+0.0%** | Minimal anchors suffice in smooth grid spaces |
| World Shift — Naive Hippocampus | `four_rooms_break.py` | 86.5% | — | Room 0 drops to **45.8%** (haunted by stale snapshots) |
| World Shift — Surprise Reconsolidation | `four_rooms_fix.py` | **100.0%** | — | **0** false prunes on unchanged Room 1; **11** stale memories auto-evicted on surprise |

### 2. Continuous Physics — Shifting Gravity (Moon → Earth → Jupiter)
Scores are average survival steps out of `200` (5 fixed starting tilts per planet, 50 Hz physics).

| Regime & Method | Script | Params | Moon | Earth | Jupiter | Final Avg | BWT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Labeled — Naive | `gravity_pole.py` | 5,062 | 4.4 | 200.0 | 200.0 | 67.4% | -48.9% |
| Labeled — Continual (Hippocampus + Sleep) | `gravity_pole.py` | 5,062 | **200.0** | **196.6** | **200.0** | **99.4%** | **-0.9%** |
| **Blind (Zero Labels) — Naive** | `gravity_pole_blind.py` | 11,238 | 8.0 | 200.0 | 200.0 | 68.0% | -48.6% |
| **Blind (Zero Labels) — Continual** | `gravity_pole_blind.py` | 11,238 | **154.6** | **200.0** | **200.0** | **92.4%** | **-11.4%** |

* **Live Blind Mid-Flight Shift (`gravity_pole_blind.py`):** Starting on Moon and silently swapping physics to Earth at step 65 and Jupiter at step 130 (zero reset, zero label), the blind continual agent survived **200/200 steps** (finishing at `+1.1°`).

---

## Key Observations & Open Limitations
* **Stale-Memory Sabotage:** Replay prevents forgetting, *until* a previously learned environment changes. Without surprise-gated memory reconsolidation (`four_rooms_fix.py`), replay actively forces the policy back toward obsolete goals.
* **Frame-0 Observability Ambiguity (Blind Physics):** In `gravity_pole_blind.py`, Moon performance dipped from `199.0` to `154.6` after learning Jupiter (`-11.4%` BWT). At `step=0`, the proprioceptive history is zero across every planet, creating an overlapping input state where Jupiter's high-thrust optimal actions conflict with Moon's safe probing actions. Next iterations will explore **safe-probe priors** and **surprise-weighted memory eviction** in continuous state spaces.

---

## Quick Start

```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)

# Run experiments (each includes a live terminal ASCII viewer where applicable)
python four_rooms.py
python four_rooms_cl.py
python four_rooms_break.py
python four_rooms_fix.py
python gravity_pole.py
python gravity_pole_blind.py
