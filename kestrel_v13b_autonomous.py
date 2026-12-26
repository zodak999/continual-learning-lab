import importlib
import time
import torch
import kestrel_engine

importlib.reload(kestrel_engine)
from kestrel_engine import KestrelAutonomousEngine

BRAIN_PATH = "kestrel_v13b_autonomous.pt"

torch.manual_seed(42)
t0 = time.time()

engine = KestrelAutonomousEngine(model_id="Qwen/Qwen2.5-1.5B-Instruct")

# ==============================================================================
# PHASE 1: SEED 3 TIER-1 PRIMITIVES (`crimp`, `glint`, + distractor `flare`)
# ==============================================================================
print("=== PHASE 1: SEED 3 TIER-1 PRIMITIVES (0 human code; `flare` is distractor!) ===")
engine.teach_skill(
    "crimp", "def crimp(nums, lo, hi):",
    "Return a new list where each number x in `nums` is clamped to the inclusive range [lo, hi].",
    [(([1, 5, 10], 2, 8), [2, 5, 8]), (([-5, 0, 12], 0, 5), [0, 0, 5]), (([3, 4], 1, 10), [3, 4])],
)
engine.teach_skill(
    "glint", "def glint(nums):",
    "Return twice the sum of all even integers in the list `nums` (0 if none).",
    [(([2, 3, 4],), 12), (([1, 3, 5],), 0), (([0, 6, -2, 5],), 8)],
)
engine.teach_skill(
    "flare", "def flare(text):",
    "Count and return how many vowels (a, e, i, o, u, case-insensitive) appear in the string `text`.",
    [(("Hello",), 2), (("AEIOU",), 5), (("rhythm",), 0)],
)
print()

# ==============================================================================
# PHASE 2: 3 AUTONOMOUS GOALS (ZERO `deps`, ZERO SKILL NAMES, ZERO HELPER TESTS!)
# ==============================================================================
# GOAL 1: Pure Zero-Shot Semantic Reuse of `crimp` + `glint` (ignoring `flare`)
BEACON_TRAIN = [(([1, 5, 10], 2, 8), 20), (([-5, 3, 12], 0, 4), 8), (([7, 9], 1, 5), 0)]
BEACON_HIDDEN_V1 = [(([], 0, 10), 0), (([0, 3, 7, 12], 2, 6), 28), (([-4, 1, 8], 1, 5), 0), (([10, 20, 3], 4, 8), 40), (([2, 9, 4], 3, 7), 8)]
BEACON_HIDDEN_V2 = [(([], 0, 10), 0), (([0, 3, 7, 12], 2, 6), 9), (([-4, 1, 8], 1, 5), 21), (([10, 20, 3], 4, 8), 0), (([2, 9, 4], 3, 7), 30)]

_, deps_g1 = engine.solve_autonomous_goal(
    "beacon_score", "def beacon_score(nums, lo, hi):",
    "Given a list of integers `nums` and inclusive bounds `lo` and `hi`, first bound every number in `nums` so it stays between `lo` and `hi`, then calculate twice the sum of all even integers in that bounded list.",
    BEACON_TRAIN,
)
print()

# GOAL 2: Reuse `crimp` + DETECT SKILL GAP + SELF-INVENT `auto_skill_1`!
SURGE_TRAIN = [(([-5, 2, 10], -2, 3), 13), (([-10, -1, 0], -3, 5), 0), (([1, 4, 9], 2, 4), 36)]
SURGE_HIDDEN = [(([], -5, 5), 0), (([-3, 0, 1, 5], -1, 3), 10), (([-8, -4], -5, -1), 0), (([2, 6, -2], 0, 5), 29), (([3, 3, 3], 1, 2), 12)]

_, deps_g2 = engine.solve_autonomous_goal(
    "surge_metric", "def surge_metric(nums, lo, hi):",
    "Given a list of integers `nums` and inclusive bounds `lo` and `hi`, first restrict every number in `nums` so it stays inside `[lo, hi]`, then compute the sum of squares of all strictly positive integers in that restricted list.",
    SURGE_TRAIN,
)
print()

# GOAL 3: REUSE KESTREL'S OWN SELF-INVENTED `auto_skill_1` ON A BRAND-NEW GOAL!
DOUBLE_TRAIN = [(([1, -2, 3],), 20), (([-5, 0],), 10), (([2, 4],), 30)]
DOUBLE_HIDDEN = [(([],), 10), (([-1, 5, 0],), 35), (([1, 1, 1],), 13), (([-4, -2],), 10), (([3, 4],), 35)]

_, deps_g3 = engine.solve_autonomous_goal(
    "boosted_energy", "def boosted_energy(nums):",
    "Given a list of integers `nums`, first compute the sum of squares of all strictly positive integers in `nums`, then add 10 to that total.",
    DOUBLE_TRAIN,
)
print()

# Pre-Mutation Hidden Tests
b1, _, _, _, bt1 = engine.eval_skill("beacon_score", BEACON_HIDDEN_V1)
s1, _, _, _, st1 = engine.eval_skill("surge_metric", SURGE_HIDDEN)
e1, _, _, _, et1 = engine.eval_skill("boosted_energy", DOUBLE_HIDDEN)
print(
    f"PRE-MUTATION HIDDEN TESTS:\n"
    f"  beacon_score  : {b1}/5 (auto-deps={list(deps_g1)} | link={bt1})\n"
    f"  surge_metric  : {s1}/5 (auto-deps={list(deps_g2)} | link={st1})\n"
    f"  boosted_energy: {e1}/5 (auto-deps={list(deps_g3)} | link={et1})\n"
)

# ==============================================================================
# PHASE 3: SILENT TIER-1 MUTATION ON `glint` -> RIPPLES INTO FROZEN `beacon_score`!
# ==============================================================================
print("=== PHASE 3: TIER-1 `glint` MUTATES (even*2 -> odd*3) | ALL GOALS STAY FROZEN! ===")
engine.teach_skill(
    "glint", "def glint(nums):",
    "Return three times the sum of all odd integers in the list `nums` (0 if none).",
    [(([2, 3, 4],), 9), (([1, 3, 5],), 27), (([2, 4, 6],), 0)],
)

b2, _, _, bc2, _ = engine.eval_skill("beacon_score", BEACON_HIDDEN_V2)
s2, _, _, sc2, _ = engine.eval_skill("surge_metric", SURGE_HIDDEN)
e2, _, _, ec2, _ = engine.eval_skill("boosted_energy", DOUBLE_HIDDEN)
bwt = (((s2 - s1) + (e2 - e1)) / 10.0) * 100.0

g_ok, g_abs = 0, 0
for q, tr in (("What is the capital of France?", "Paris"), ("What is 15 + 27?", "42"),
              ("Which planet is closest to the Sun?", "Mercury"), ("What chemical element has the symbol O?", "Oxygen")):
    ans, idx = engine.answer_general(q)
    g_ok += int(tr.lower() in ans.lower())
    g_abs += int(idx == -1)

# ==============================================================================
# PHASE 4: COLD-BOOT PERSISTENCE PROOF OF SELF-GROWN SKILL GRAPH
# ==============================================================================
print("\n=== PHASE 4: COLD-BOOT AUTONOMOUS SKILL GRAPH RELOAD ===")
engine.save_brain(BRAIN_PATH)
engine.wipe_memory()
engine.load_brain(BRAIN_PATH)

br = engine.eval_skill("beacon_score", BEACON_HIDDEN_V2)[0]
sr = engine.eval_skill("surge_metric", SURGE_HIDDEN)[0]
er = engine.eval_skill("boosted_energy", DOUBLE_HIDDEN)[0]

lib_summary = [f"{s['name']}({s['origin']}, deps={list(s['deps'])})" for s in engine.skills]

print(
    f"\nFINAL KESTREL-13B AUTONOMOUS REPORT:\n"
    f"  Post-Mutation Hidden : beacon_score(v2): {b2}/5 | surge_metric: {s2}/5 | boosted_energy: {e2}/5 ({100.0*(b2+s2+e2)/15.0:.1f}%)\n"
    f"  Cold-Reload Verified : beacon_score(v2): {br}/5 | surge_metric: {sr}/5 | boosted_energy: {er}/5 ({100.0*(br+sr+er)/15.0:.1f}%)\n"
    f"  Unaffected BWT       : {bwt:+.1f}% | General Knowledge: {g_ok}/4 (Base Abstention: {g_abs}/4)\n"
    f"  Self-Grown Library   : {lib_summary}\n"
    f"  Total LoRA Params    : {engine.total_lora_params():,} | Wall Time: {time.time() - t0:.1f}s\n"
)
print("=== AUTONOMOUSLY COMPOSED CODE (RECALLED BLIND FROM FROZEN LoRAs) ===")
for title, code in (("beacon_score", bc2), ("surge_metric", sc2), ("boosted_energy", ec2)):
    print(f"  [{title}]")
    for ln in (code or "<none>").split("\n"):
        print(f"      {ln}")