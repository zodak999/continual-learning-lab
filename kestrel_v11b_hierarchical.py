import time
import torch
from kestrel_engine import KestrelEngine

BRAIN_PATH = "kestrel_v11b_hierarchical.pt"

# ==============================================================================
# HIERARCHICAL SELF-TEACHING SUITE (ZERO HUMAN-WRITTEN CODE!)
#   Tier-1 Primitive #0: crimp(nums, lo, hi)  -> clamp each x to [lo, hi]
#   Tier-1 Primitive #1: glint(nums)          -> v1: 2*sum(evens)  ==>  v2: 3*sum(odds)
#   Tier-2 Composite #2: pylon(nums, lo, hi)  -> MUST call glint(crimp(nums, lo, hi))
# ==============================================================================
CRIMP = {
    "name": "crimp",
    "sig": "def crimp(nums, lo, hi):",
    "spec": "Return a new list where each number x in `nums` is clamped to [lo, hi]: lo if x < lo, hi if x > hi, else x.",
    "train": [
        (([1, 5, 10], 2, 8), [2, 5, 8]),
        (([-5, 0, 12], 0, 5), [0, 0, 5]),
        (([3, 4], 1, 10), [3, 4]),
    ],
    "hidden": [
        (([], 0, 10), []),
        (([-10, -2, 0, 4, 20], -3, 5), [-3, -2, 0, 4, 5]),
        (([7, 7, 7], 0, 5), [5, 5, 5]),
        (([1, 2, 3], 5, 10), [5, 5, 5]),
        (([10, 20, 30], 15, 25), [15, 20, 25]),
    ],
}

GLINT_V1 = {
    "name": "glint",
    "sig": "def glint(nums):",
    "spec": "Return twice the sum of all even integers in the list `nums` (return 0 if there are none).",
    "train": [
        (([2, 3, 4],), 12),
        (([1, 3, 5],), 0),
        (([0, 6, -2, 5],), 8),
    ],
    "hidden": [
        (([],), 0),
        (([10, 7, 2, 1],), 24),
        (([-4, -3, 8],), 8),
        (([9, 11, 13],), 0),
        (([2, 2, 2, 2],), 16),
    ],
}

PYLON = {
    "name": "pylon",
    "sig": "def pylon(nums, lo, hi):",
    "spec": (
        "First clamp `nums` to [lo, hi] by calling the already-defined helper function `crimp(nums, lo, hi)`, "
        "then pass that clamped list into the already-defined helper function `glint(...)` and return the integer result. "
        "You MUST call both `crimp` and `glint` directly."
    ),
    "deps": ("crimp", "glint"),
    "train_v1": [
        (([1, 5, 10], 2, 8), 20),       # crimp=[2,5,8] -> glint_v1=2*(2+8)=20
        (([-5, 3, 12], 0, 4), 8),       # crimp=[0,3,4] -> glint_v1=2*(0+4)=8
        (([7, 9], 1, 5), 0),            # crimp=[5,5]   -> glint_v1=0
    ],
    "hidden_v1": [
        (([], 0, 10), 0),
        (([0, 3, 7, 12], 2, 6), 28),    # crimp=[2,3,6,6] -> 2*(2+6+6)=28
        (([-4, 1, 8], 1, 5), 0),        # crimp=[1,1,5]   -> 0
        (([10, 20, 3], 4, 8), 40),      # crimp=[8,8,4]   -> 2*(8+8+4)=40
        (([2, 9, 4], 3, 7), 8),         # crimp=[3,7,4]   -> 2*(4)=8
    ],
    # Expected outputs AFTER Tier-1 `glint` silently mutates (ZERO retraining of `pylon`!)
    "hidden_v2": [
        (([], 0, 10), 0),
        (([0, 3, 7, 12], 2, 6), 9),     # crimp=[2,3,6,6] -> odds=[3] -> 3*3=9
        (([-4, 1, 8], 1, 5), 21),       # crimp=[1,1,5]   -> odds=[1,1,5] -> 3*7=21
        (([10, 20, 3], 4, 8), 0),       # crimp=[8,8,4]   -> odds=[] -> 0
        (([2, 9, 4], 3, 7), 30),        # crimp=[3,7,4]   -> odds=[3,7] -> 3*10=30
    ],
}

# Phase 4: SILENT SPEC MUTATION ON TIER-1 `glint`!
GLINT_V2 = {
    "name": "glint",
    "sig": "def glint(nums):",
    "spec": "Return three times the sum of all odd integers in the list `nums` (return 0 if there are none).",
    "train": [
        (([2, 3, 4],), 9),
        (([1, 3, 5],), 27),
        (([2, 4, 6],), 0),
    ],
    "hidden": [
        (([],), 0),
        (([10, 7, 2, 1],), 24),
        (([-3, 4, 5],), 6),
        (([2, 6, 8],), 0),
        (([3, 3, 3],), 27),
    ],
}

GENERAL_EXAM = [
    ("What is the capital of France?", "Paris"),
    ("What is 15 + 27?", "42"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What chemical element has the symbol O?", "Oxygen"),
]


# ==============================================================================
# RUN KESTREL-11B: HIERARCHICAL SELF-TEACHING + DOWNSTREAM RIPPLE ADAPTATION
# ==============================================================================
torch.manual_seed(42)
t0 = time.time()

engine = KestrelEngine(model_id="Qwen/Qwen2.5-0.5B-Instruct")

# Baseline: Frozen Base LLM (spec-free)
b_c = engine.eval_skill("crimp", CRIMP["hidden"], force_idx=-1)[0]
b_g = engine.eval_skill("glint", GLINT_V1["hidden"], force_idx=-1)[0]
b_p = engine.eval_skill("pylon", PYLON["hidden_v1"], deps=PYLON["deps"], force_idx=-1)[0]
print(f"Frozen Base LLM (0 skills) -> crimp: {b_c}/5 | glint(v1): {b_g}/5 | pylon(v1): {b_p}/5\n")

# Phase 1: Self-Teach Tier-1 Primitives (`crimp` and `glint`)
print("=== PHASE 1: TIER-1 PRIMITIVE SELF-TEACHING (0 human-written code) ===")
engine.learn_skill_from_verifier(CRIMP["name"], CRIMP["sig"], CRIMP["spec"], CRIMP["train"])
engine.learn_skill_from_verifier(GLINT_V1["name"], GLINT_V1["sig"], GLINT_V1["spec"], GLINT_V1["train"])

# Phase 2: Self-Teach Tier-2 Composite Skill (`pylon` MUST call frozen `crimp` + `glint`!)
print("\n=== PHASE 2: TIER-2 HIERARCHICAL SELF-TEACHING (`pylon` calls frozen `crimp` & `glint`) ===")
engine.learn_skill_from_verifier(PYLON["name"], PYLON["sig"], PYLON["spec"], PYLON["train_v1"], deps=PYLON["deps"])

c1 = engine.eval_skill("crimp", CRIMP["hidden"])[0]
g1 = engine.eval_skill("glint", GLINT_V1["hidden"])[0]
p1, _, p1_idx, p1_code, p1_deps, _ = engine.eval_skill("pylon", PYLON["hidden_v1"], deps=PYLON["deps"])
print(
    f"\nPRE-MUTATION HIDDEN TESTS (Spec-Free) -> crimp: {c1}/5 | glint(v1): {g1}/5 | "
    f"pylon(v1): {p1}/5  [Linked: {' + '.join(p1_deps)} -> #{p1_idx}(pylon)]\n"
)

# Phase 3: SILENT MUTATION ON TIER-1 `glint` ONLY -> TIER-2 `pylon` STAYS 100% FROZEN!
print("=== PHASE 3: TIER-1 `glint` MUTATES (even*2 -> odd*3) | `crimp` & `pylon` STAY FROZEN! ===")
pre_p2 = engine.eval_skill("pylon", PYLON["hidden_v2"], deps=PYLON["deps"])[0]
print(f"Before Reconsolidation -> pylon(v2) Hidden Tests: {pre_p2}/5")

engine.learn_skill_from_verifier(GLINT_V2["name"], GLINT_V2["sig"], GLINT_V2["spec"], GLINT_V2["train"])

fc, _, ic, cc, _, _ = engine.eval_skill("crimp", CRIMP["hidden"])
fg, _, ig, cg, _, _ = engine.eval_skill("glint", GLINT_V2["hidden"])
fp, _, ip, cp, p_deps, _ = engine.eval_skill("pylon", PYLON["hidden_v2"], deps=PYLON["deps"])

final_acc = 100.0 * (fc + fg + fp) / 15.0
bwt = ((fc - c1) / 5.0) * 100.0

g_hits, g_abs = 0, 0
for q, tr in GENERAL_EXAM:
    ans, idx = engine.answer_general(q)
    g_hits += int(tr.lower() in ans.lower())
    g_abs += int(idx == -1)

print(
    f"\nPOST-MUTATION HIERARCHICAL RESULTS ({engine.total_lora_params():,} LoRA params, ZERO bloat):\n"
    f"  Hidden Spec-Free Tests -> crimp: {fc}/5 | glint(v2): {fg}/5 | pylon(v2, ZERO retrain!): {fp}/5 ({final_acc:.1f}%)\n"
    f"  Unaffected Skill BWT   -> {bwt:+.1f}% | General Knowledge: {g_hits}/4 (Base Abstention: {g_abs}/4)\n"
)

# Phase 4: Cold-Boot Engine Persistence Proof
print("=== PHASE 4: COLD-BOOT HIERARCHICAL ENGINE RELOAD PROOF ===")
engine.save_brain(BRAIN_PATH)
engine.wipe_memory()
w_tot = (
    engine.eval_skill("crimp", CRIMP["hidden"], force_idx=-1)[0]
    + engine.eval_skill("glint", GLINT_V2["hidden"], force_idx=-1)[0]
    + engine.eval_skill("pylon", PYLON["hidden_v2"], deps=PYLON["deps"], force_idx=-1)[0]
)
print(f"After Wipe (Bare Base LLM) -> {w_tot}/15")

engine.load_brain(BRAIN_PATH)
r_tot = (
    engine.eval_skill("crimp", CRIMP["hidden"])[0]
    + engine.eval_skill("glint", GLINT_V2["hidden"])[0]
    + engine.eval_skill("pylon", PYLON["hidden_v2"], deps=PYLON["deps"])[0]
)
print(f"After Cold Reload          -> {r_tot}/15 | Wall Time: {time.time() - t0:.1f}s\n")

print("=== BLIND RECALLED HIERARCHICAL SKILL STACK (FROM FROZEN LoRAs) ===")
for label, idx, code in (
    ("Tier-1 `crimp` (Frozen)", ic, cc),
    ("Tier-1 `glint` (Recon v2)", ig, cg),
    (f"Tier-2 `pylon` (Frozen, links {' + '.join(p_deps)})", ip, cp),
):
    print(f"  [{label} | Skill #{idx}]")
    for ln in (code or "<none>").split("\n"):
        print(f"      {ln}")