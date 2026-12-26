import time
import torch
from kestrel_engine import KestrelEngine

BRAIN_PATH = "kestrel_v12b_agent.pt"

torch.manual_seed(42)
t0 = time.time()

kestrel = KestrelEngine(model_id="Qwen/Qwen2.5-1.5B-Instruct")

# ==============================================================================
# PHASE 1: LEARN 3 WORLDS -> DEEP SLEEP COMPRESSION INTO 1 FIXED NEOCORTEX
# ==============================================================================
print("=== PHASE 1: WAKE WORLDS -> DEEP SLEEP COMPRESSION (3 WORLDS -> 1 NEOCORTEX) ===")
for w, s, p, v in (
    ("VALKYRIE",   "Valkyrie Station", "readings",     "[1, 5, 10]"),
    ("VALKYRIE",   "Valkyrie Station", "lo_bound",     "2"),
    ("VALKYRIE",   "Valkyrie Station", "hi_bound",     "8"),
    ("VALKYRIE",   "Valkyrie Station", "primary fuel", "Hydrazine-9"),
    ("HYPERION",   "Hyperion Base",    "readings",     "[-4, 1, 9]"),
    ("HYPERION",   "Hyperion Base",    "lo_bound",     "1"),
    ("HYPERION",   "Hyperion Base",    "hi_bound",     "6"),
    ("HYPERION",   "Hyperion Base",    "commander",    "Dr. Nira"),
    ("AETHELGARD", "Aethelgard",       "capital city", "Solspire"),
    ("AETHELGARD", "Aethelgard",       "currency",     "Sunmarks"),
):
    kestrel.wake_fact(w, s, p, v)

kestrel.consolidate_facts()
kestrel.deep_sleep()

# ==============================================================================
# PHASE 2: HIERARCHICAL SELF-TEACHING PYTHON TOOLS (0 HUMAN-WRITTEN CODE!)
# ==============================================================================
print("=== PHASE 2: HIERARCHICAL SELF-TEACHING (`crimp` + `glint` -> `pylon`) ===")
kestrel.teach_skill(
    "crimp", "def crimp(nums, lo, hi):",
    "Return a new list where each number x in `nums` is clamped to [lo, hi]: lo if x < lo, hi if x > hi, else x.",
    [(([1, 5, 10], 2, 8), [2, 5, 8]), (([-5, 0, 12], 0, 5), [0, 0, 5]), (([3, 4], 1, 10), [3, 4])],
)
kestrel.teach_skill(
    "glint", "def glint(nums):",
    "Return twice the sum of all even integers in `nums` (0 if none).",
    [(([2, 3, 4],), 12), (([1, 3, 5],), 0), (([0, 6, -2, 5],), 8)],
)
kestrel.teach_skill(
    "pylon", "def pylon(nums, lo, hi):",
    "First call the already-defined helper `crimp(nums, lo, hi)`, then pass its result into `glint(...)` and return the integer. You MUST call both `crimp` and `glint` directly.",
    [(([1, 5, 10], 2, 8), 20), (([-5, 3, 12], 0, 4), 8), (([7, 9], 1, 5), 0)],
    deps=("crimp", "glint"),
)

# ==============================================================================
# PHASE 3: CROSS-MODAL EXECUTION (COMPRESSED NEOCORTEX FACTS -> FROZEN TIER-2 TOOL)
# ==============================================================================
print("\n=== PHASE 3: CROSS-MODAL NEOCORTEX -> HIERARCHICAL TOOL EXECUTION ===")
v1_res, v1_in, v1_tr = kestrel.execute_world_pipeline("Valkyrie Station", "pylon")
h1_res, h1_in, h1_tr = kestrel.execute_world_pipeline("Hyperion Base", "pylon")
print(f"  Valkyrie Station {v1_in} -> pylon = {v1_res} (expected 20) [{'PASS' if v1_res == 20 else 'MISS'}] | {v1_tr}")
print(f"  Hyperion Base    {h1_in} -> pylon = {h1_res} (expected 12) [{'PASS' if h1_res == 12 else 'MISS'}] | {h1_tr}")

# ==============================================================================
# PHASE 4: DOUBLE LIVE MUTATION (1. NEOCORTEX FACT PATCH  2. TIER-1 SKILL MUTATION)
# ==============================================================================
print("\n=== PHASE 4A: MUTATE VALKYRIE TELEMETRY IN FROZEN NEOCORTEX ([1,5,10] -> [0,3,4,12]) ===")
kestrel.wake_fact("VALKYRIE", "Valkyrie Station", "readings", "[0, 3, 4, 12]")
kestrel.consolidate_facts()

v2_res, v2_in, v2_tr = kestrel.execute_world_pipeline("Valkyrie Station", "pylon")
print(f"  Valkyrie Station {v2_in} -> pylon = {v2_res} (expected 28, ZERO skill retrain!) [{'PASS' if v2_res == 28 else 'MISS'}] | {v2_tr}")

print("\n=== PHASE 4B: MUTATE TIER-1 `glint` (even*2 -> odd*3) | `pylon` & WORLDS STAY FROZEN! ===")
kestrel.teach_skill(
    "glint", "def glint(nums):",
    "Return three times the sum of all odd integers in `nums` (0 if none).",
    [(([2, 3, 4],), 9), (([1, 3, 5],), 27), (([2, 4, 6],), 0)],
)

v3_res, v3_in, v3_tr = kestrel.execute_world_pipeline("Valkyrie Station", "pylon")
h3_res, h3_in, h3_tr = kestrel.execute_world_pipeline("Hyperion Base", "pylon")
print(f"  Valkyrie Station {v3_in} -> pylon = {v3_res} (expected 9, ZERO Tier-2 retrain!)  [{'PASS' if v3_res == 9 else 'MISS'}] | {v3_tr}")
print(f"  Hyperion Base    {h3_in} -> pylon = {h3_res} (expected 6, ZERO Tier-2 retrain!)  [{'PASS' if h3_res == 6 else 'MISS'}] | {h3_tr}")

# Re-merge the Valkyrie Hippocampal Patch back into the single Neocortex during Sleep #2
kestrel.deep_sleep()

# ==============================================================================
# PHASE 5: FULL UNIFIED PERSISTENCE & GENERAL KNOWLEDGE NON-INTERFERENCE
# ==============================================================================
print("=== PHASE 5: UNIFIED COLD-BOOT RELOAD & GENERAL KNOWLEDGE CHECK ===")
kestrel.save_brain(BRAIN_PATH)
kestrel.wipe_memory()
kestrel.load_brain(BRAIN_PATH)

vr, _, vr_tr = kestrel.execute_world_pipeline("Valkyrie Station", "pylon")
hr, _, hr_tr = kestrel.execute_world_pipeline("Hyperion Base", "pylon")
a_ans, _, a_own, _ = kestrel.recall_fact("What is the capital city of Aethelgard?")

gen_ok, gen_abs = 0, 0
for q, tr in (("What is the capital of France?", "Paris"), ("What is 15 + 27?", "42"),
              ("Which planet is closest to the Sun?", "Mercury"), ("What chemical element has the symbol O?", "Oxygen")):
    ans, _, own, _ = kestrel.recall_fact(q)
    gen_ok += int(tr.lower() in ans.lower())
    gen_abs += int(own[0] == "base")

print(f"  Cold-Reload Valkyrie->pylon : {vr} (expected 9)  [{'PASS' if vr == 9 else 'MISS'}] | {vr_tr}")
print(f"  Cold-Reload Hyperion->pylon : {hr} (expected 6)  [{'PASS' if hr == 6 else 'MISS'}] | {hr_tr}")
print(f"  Cold-Reload Aethelgard      : {a_ans} [{'PASS' if 'solspire' in a_ans.lower() else 'MISS'}] | {a_own}")
print(f"  General Knowledge           : {gen_ok}/4 (Base LLM Abstention: {gen_abs}/4)")
print(f"  {kestrel.chat('status')}")
print(f"  Total Wall Time             : {time.time() - t0:.1f}s")