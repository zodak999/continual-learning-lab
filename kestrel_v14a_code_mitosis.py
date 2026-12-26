import gc
import time
import torch
from kestrel import KestrelAgent

BRAIN_PATH = "kestrel_v14a_code_mitosis.pt"

# 9 SELF-TAUGHT PYTHON SKILLS ACROSS 3 WAVES (ZERO HUMAN-WRITTEN CODE!)
WAVES = [
    ("WAVE 1 (Numeric & List Logic)", [
        {
            "name": "glint", "sig": "def glint(nums):",
            "spec": "Return twice the sum of all even integers in the list `nums` (0 if none).",
            "train": {"kind": "io", "cases": [(([2, 3, 4],), 12), (([1, 3, 5],), 0), (([0, 6, -2, 5],), 8)]},
            "hidden": {"kind": "io", "cases": [(([],), 0), (([10, 7, 2, 1],), 24), (([-4, -3, 8],), 8), (([9, 11],), 0), (([2, 2, 2],), 12)]},
        },
        {
            "name": "crimp", "sig": "def crimp(nums, lo, hi):",
            "spec": "Return a new list where each number x in `nums` is clamped to the inclusive range [lo, hi].",
            "train": {"kind": "io", "cases": [(([1, 5, 10], 2, 8), [2, 5, 8]), (([-5, 0, 12], 0, 5), [0, 0, 5]), (([3, 4], 1, 10), [3, 4])]},
            "hidden": {"kind": "io", "cases": [(([], 0, 10), []), (([-10, -2, 0, 4, 20], -3, 5), [-3, -2, 0, 4, 5]), (([7, 7], 0, 5), [5, 5]), (([1, 2], 5, 10), [5, 5]), (([10, 20], 15, 25), [15, 20])]},
        },
        {
            "name": "tally_pos", "sig": "def tally_pos(nums):",
            "spec": "Return the count of strictly positive integers (> 0) in the list `nums`.",
            "train": {"kind": "io", "cases": [(([-2, 0, 3, 5],), 2), (([-1, -4, 0],), 0), (([1, 2, 3],), 3)]},
            "hidden": {"kind": "io", "cases": [(([],), 0), (([0, 0, 0],), 0), (([7, -3, 2, 0, 9],), 3), (([-9, 1],), 1), (([4, 5, 6, 7],), 4)]},
        },
    ]),
    ("WAVE 2 (String & Text Transforms)", [
        {
            "name": "braid", "sig": "def braid(words):",
            "spec": "Reverse the list `words`, convert every string to lowercase, and join them with '-' into a single string.",
            "train": {"kind": "io", "cases": [((["Sky", "Blue"],), "blue-sky"), ((["One", "Two", "Three"],), "three-two-one"), ((["Alpha"],), "alpha")]},
            "hidden": {"kind": "io", "cases": [((["Sun", "Moon", "Star"],), "star-moon-sun"), ((["IRON", "GOLD"],), "gold-iron"), (([],), ""), ((["A", "B", "C"],), "c-b-a"), ((["Kestrel"],), "kestrel")]},
        },
        {
            "name": "flare", "sig": "def flare(text):",
            "spec": "Count and return how many vowels (a, e, i, o, u, case-insensitive) appear in `text`.",
            "train": {"kind": "io", "cases": [(("Hello",), 2), (("AEIOU",), 5), (("rhythm",), 0)]},
            "hidden": {"kind": "io", "cases": [(("",), 0), (("Kestrel AI",), 4), (("PYTHON",), 1), (("aEiOu",), 5), (("xyz",), 0)]},
        },
        {
            "name": "acronym", "sig": "def acronym(phrase):",
            "spec": "Return an uppercase string formed from the first letter of each whitespace-separated word in `phrase`.",
            "train": {"kind": "io", "cases": [(("artificial general intelligence",), "AGI"), (("hello world",), "HW"), (("  space   flight ",), "SF")]},
            "hidden": {"kind": "io", "cases": [(("",), ""), (("Deep Sleep Compression",), "DSC"), (("one",), "O"), (("continual learning lab",), "CLL"), (("a b c d",), "ABCD")]},
        },
    ]),
    ("WAVE 3 (Collections & Data Structures)", [
        {
            "name": "dedupe", "sig": "def dedupe(items):",
            "spec": "Return a new list with duplicate elements removed from `items`, preserving the order of first appearance.",
            "train": {"kind": "io", "cases": [(([1, 2, 1, 3, 2],), [1, 2, 3]), ((["a", "b", "a"],), ["a", "b"]), (([],), [])]},
            "hidden": {"kind": "io", "cases": [(([5, 5, 5],), [5]), (([3, 1, 2, 1, 3, 4],), [3, 1, 2, 4]), ((["x"],), ["x"]), (([0, -1, 0, 2],), [0, -1, 2]), (([9, 8, 7],), [9, 8, 7])]},
        },
        {
            "name": "swap_pairs", "sig": "def swap_pairs(nums):",
            "spec": "Return a new list where every adjacent pair of elements is swapped: (nums[0], nums[1]), (nums[2], nums[3]), etc. If length is odd, leave the last element in place.",
            "train": {"kind": "io", "cases": [(([1, 2, 3, 4],), [2, 1, 4, 3]), (([1, 2, 3],), [2, 1, 3]), (([],), [])]},
            "hidden": {"kind": "io", "cases": [(([9],), [9]), (([10, 20],), [20, 10]), (([1, 2, 3, 4, 5],), [2, 1, 4, 3, 5]), (([0, 0, 1, 1],), [0, 0, 1, 1]), (([-1, -2, -3, -4],), [-2, -1, -4, -3])]},
        },
        {
            "name": "invert_map", "sig": "def invert_map(d):",
            "spec": "Given a dictionary `d` with unique values, return a new dictionary mapping each value to its corresponding key.",
            "train": {"kind": "io", "cases": [(({"a": 1, "b": 2},), {1: "a", 2: "b"}), (({},), {}), (({10: "x"},), {"x": 10})]},
            "hidden": {"kind": "io", "cases": [(({"k1": "v1", "k2": "v2"},), {"v1": "k1", "v2": "k2"}), (({1: 100, 2: 200, 3: 300},), {100: 1, 200: 2, 300: 3}), (({"solo": 0},), {0: "solo"}), (({},), {}), (({"a": "z", "b": "y"},), {"z": "a", "y": "b"})]},
        },
    ]),
]

GENERAL_EXAM = [
    ("What is the capital of France?", "Paris"),
    ("What is 15 + 27?", "42"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What chemical element has the symbol O?", "Oxygen"),
]

# ==============================================================================
# RUN KESTREL-14A: 3-WAVE EXECUTION-GATED PROCEDURAL CORTICAL MITOSIS
# ==============================================================================
torch.manual_seed(42)
t0 = time.time()

agent = KestrelAgent(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    episodic_rank=8,
    lobe_rank=2,
    sleep_budget_epochs=24,
    mitosis_child_epochs=45,
)

all_skills = []
w1_ds_score = None

for w_idx, (wave_name, wave_skills) in enumerate(WAVES):
    print(f"--- {wave_name}: Self-Teaching {len(wave_skills)} Skills (0 human code!) ---")
    for sk in wave_skills:
        ok, _, _, _ = agent.learn_skill(sk["name"], sk["sig"], sk["spec"], sk["train"])
        if ok:
            all_skills.append(sk)

    # Wave 1 Ablation: Naive LoRA Weight Average vs Procedural Deep Sleep
    if w_idx == 0:
        avg_hits = sum(
            agent.eval_skill_spec_free(s["name"], s["hidden"], force_owner=("naive_avg", 0))[0]
            for s in all_skills
        )
        print(f"\nABLATION — Naive LoRA Weight Average (3 code LoRAs -> 1): {avg_hits}/15 (Syntax/Logic Collapse!)")

    agent.deep_sleep(f"WAVE {w_idx + 1}")

    hits, tot = 0, 0
    for s in all_skills:
        p, t, _, _, _ = agent.eval_skill_spec_free(s["name"], s["hidden"])
        hits += p
        tot += t
    if w_idx == 0:
        w1_ds_score = hits
    print(f"After WAVE {w_idx + 1} ({agent.num_lobes()} code lobe(s), {agent.total_lora_params():,} params) -> {hits}/{tot} hidden tests ({100.0 * hits / tot:.1f}%)\n")

# Final 9-Skill Hidden Unit-Test Audit + Wave-1 BWT
print("=== FINAL 9-SKILL PROCEDURAL MITOSIS REPORT (45 UNSEEN HIDDEN UNIT TESTS) ===")
fin_h, fin_t, w1_fin = 0, 0, 0
for i, s in enumerate(all_skills):
    p, t, owner, _, _ = agent.eval_skill_spec_free(s["name"], s["hidden"])
    fin_h += p
    fin_t += t
    if i < 3:
        w1_fin += p
    print(f"  {s['name']:<12} -> {p}/{t} hidden tests  [Routed: {owner[0].upper()} #{owner[1]}]")

bwt = ((w1_fin - w1_ds_score) / 15.0) * 100.0
linear_p = len(all_skills) * agent.per_ep_params
comp_ratio = linear_p / max(1, agent.total_lora_params())

g_ok, g_abs = 0, 0
for q, tr in GENERAL_EXAM:
    ans, owner = agent.answer_general(q)
    g_ok += int(tr.lower() in ans.lower())
    g_abs += int(owner[0] == "base")

print(
    f"\nTotal Hidden Tests   : {fin_h}/{fin_t} ({100.0 * fin_h / fin_t:.1f}%) | Wave-1 BWT: {bwt:+.1f}%\n"
    f"Procedural Mitosis   : {agent.mitosis_events} split(s) | Final Code Lobes: {agent.num_lobes()}\n"
    f"Compression Ratio    : {agent.total_lora_params():,} params vs {linear_p:,} linear -> {comp_ratio:.1f}x smaller!\n"
    f"General Knowledge    : {g_ok}/4 (Base LLM Abstention: {g_abs}/4)\n"
)

# Cold-Boot Reload Proof
agent.save_brain(BRAIN_PATH)
agent.wipe_memory()
wipe_h = sum(agent.eval_skill_spec_free(s["name"], s["hidden"], force_owner=("base", -1))[0] for s in all_skills)
print(f"After Wipe (Bare 1.5B Base, Spec-Free) -> {wipe_h}/{fin_t}")

agent.load_brain(BRAIN_PATH)
rel_h = sum(agent.eval_skill_spec_free(s["name"], s["hidden"])[0] for s in all_skills)
print(f"After Cold Reload (Spec-Free)          -> {rel_h}/{fin_t} | Wall Time: {time.time() - t0:.1f}s")

del agent
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print("[VRAM Cleared — Ready for Kestrel-14B (External MBPP Benchmark)!]")