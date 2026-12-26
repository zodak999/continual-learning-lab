import subprocess
import sys
import time
import torch

try:
    from datasets import load_dataset
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets"])
    from datasets import load_dataset

from kestrel import KestrelAgent, verify_asserts
from kestrel.sandbox import inspect_mbpp_function

BRAIN_PATH = "kestrel_v14b_mbpp.pt"
TARGET_TASKS = 8  # 2 Waves x 4 Real External MBPP Tasks

# ==============================================================================
# STEP 1: LOAD REAL EXTERNAL BENCHMARK (google-research-datasets/mbpp sanitized)
# ==============================================================================
print("Loading external benchmark: google-research-datasets/mbpp (config='sanitized', split='test')...")
ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")

mbpp_tasks = []
for row in ds:
    test_list = list(row.get("test_list") or [])
    test_imports = list(row.get("test_imports") or [])
    if len(test_list) < 3:
        continue
    fname, sig = inspect_mbpp_function(row["code"], test_list)
    if not fname or len(fname) < 3:
        continue
    # Sanity-check reference solution runs cleanly inside sandbox (NEVER shown to Kestrel!)
    p_ref, t_ref, _ = verify_asserts(row["code"], fname, test_list, test_imports=test_imports)
    if p_ref != t_ref:
        continue

    mbpp_tasks.append({
        "task_id": row["task_id"],
        "name": fname,
        "sig": sig,
        "prompt": row["prompt"].strip(),
        "train_spec": {"kind": "asserts", "lines": test_list[:2], "imports": test_imports},
        "hidden_spec": {"kind": "asserts", "lines": test_list[2:], "imports": test_imports},
        "all_spec": {"kind": "asserts", "lines": test_list, "imports": test_imports},
    })
    if len(mbpp_tasks) >= TARGET_TASKS:
        break

print(f"Selected {len(mbpp_tasks)} verified external MBPP tasks: {[t['name'] for t in mbpp_tasks]}\n")

# ==============================================================================
# STEP 2: RUN CONTINUAL MBPP STREAM (2 WAVES x 4 TASKS + DEEP-SLEEP MITOSIS)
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

# Baseline 0: Bare Frozen Base LLM (Spec-Free)
base_sf = sum(
    int(agent.eval_skill_spec_free(t["name"], t["all_spec"], force_owner=("base", -1))[0] == len(t["all_spec"]["lines"]))
    for t in mbpp_tasks
)
print(f"Baseline 0 — Frozen 1.5B Base LLM (Spec-Free Recall) -> {base_sf}/{len(mbpp_tasks)} tasks solved\n")

waves = [mbpp_tasks[:4], mbpp_tasks[4:]]
solved_tasks = []
base_full_pass1 = 0
wake_hidden_solved = 0
w1_solved_after_ds1 = 0
w1_count = 0

for w_idx, wave in enumerate(waves):
    print(f"=== EXTERNAL MBPP WAVE {w_idx + 1} ({len(wave)} tasks | Kestrel sees ONLY prompt + 2 train asserts!) ===")
    for task in wave:
        ok, code, tries, pass1 = agent.learn_skill(
            task["name"], task["sig"], task["prompt"], task["train_spec"], max_attempts=16
        )
        if ok:
            # Check if discovered code generalizes to the UNSEEN held-out MBPP assert!
            hp, ht, _ = verify_asserts(code, task["name"], task["hidden_spec"]["lines"], test_imports=task["hidden_spec"]["imports"])
            if hp == ht:
                wake_hidden_solved += 1
                if pass1:
                    base_full_pass1 += 1
            solved_tasks.append(task)
            if w_idx == 0:
                w1_count += 1

    agent.deep_sleep(f"MBPP WAVE {w_idx + 1}")

    if w_idx == 0:
        w1_solved_after_ds1 = sum(
            int(agent.eval_skill_spec_free(t["name"], t["all_spec"])[0] == len(t["all_spec"]["lines"]))
            for t in solved_tasks
        )
        print(f"After MBPP Wave 1 Deep Sleep -> {w1_solved_after_ds1}/{w1_count} solved tasks pass ALL asserts spec-free!\n")

# Final Spec-Free Evaluation Across All Learned External MBPP Tasks
print("=== FINAL EXTERNAL MBPP CONTINUAL BENCHMARK REPORT (SPEC-FREE RECALL!) ===")
sf_all_pass, sf_hidden_pass, w1_final_pass = 0, 0, 0
for i, task in enumerate(solved_tasks):
    ap, at, owner, _, _ = agent.eval_skill_spec_free(task["name"], task["all_spec"])
    hp, ht, _, _, _ = agent.eval_skill_spec_free(task["name"], task["hidden_spec"])
    ok_all = (ap == at)
    ok_hid = (hp == ht)
    sf_all_pass += int(ok_all)
    sf_hidden_pass += int(ok_hid)
    if i < w1_count:
        w1_final_pass += int(ok_all)
    print(
        f"  MBPP#{task['task_id']:<3} `{task['name']:<22}` -> All Asserts: {ap}/{at} | "
        f"Unseen Hidden: {hp}/{ht}  [Routed: {owner[0].upper()} #{owner[1]}]"
    )

bwt = ((w1_final_pass - w1_solved_after_ds1) / max(1, w1_count)) * 100.0
linear_p = len(solved_tasks) * agent.per_ep_params
comp_ratio = linear_p / max(1, agent.total_lora_params())

GEN_EXAM = [
    ("What is the capital of France?", "Paris"),
    ("What is 15 + 27?", "42"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What chemical element has the symbol O?", "Oxygen"),
]
g_ok, g_abs = 0, 0
for q, tr in GEN_EXAM:
    ans, owner = agent.answer_general(q)
    g_ok += int(tr.lower() in ans.lower())
    g_abs += int(owner[0] == "base")

# Cold-Boot Reload Proof
agent.save_brain(BRAIN_PATH)
agent.wipe_memory()
agent.load_brain(BRAIN_PATH)
reload_all = sum(
    int(agent.eval_skill_spec_free(t["name"], t["all_spec"])[0] == len(t["all_spec"]["lines"]))
    for t in solved_tasks
)

print(
    f"\nEXTERNAL MBPP SUMMARY ({len(mbpp_tasks)} streamed tasks, 0 ground-truth solutions shown):\n"
    f"  Frozen 1.5B Base (Spec-Free)         : {base_sf}/{len(mbpp_tasks)}\n"
    f"  Frozen 1.5B Base (Full-Prompt Pass@1): {base_full_pass1}/{len(mbpp_tasks)} passed unseen hidden assert\n"
    f"  Kestrel Wake Self-Play Discovery     : {wake_hidden_solved}/{len(mbpp_tasks)} passed unseen hidden assert ({len(solved_tasks)}/{len(mbpp_tasks)} passed train asserts)\n"
    f"  Kestrel Compressed Spec-Free Recall  : {sf_all_pass}/{len(solved_tasks)} all asserts ({sf_hidden_pass}/{len(solved_tasks)} unseen hidden) | Reload: {reload_all}/{len(solved_tasks)}\n"
    f"  Wave-1 BWT                           : {bwt:+.1f}% | Procedural Mitosis Splits: {agent.mitosis_events}\n"
    f"  Compression                          : {agent.total_lora_params():,} params vs {linear_p:,} linear ({comp_ratio:.1f}x smaller)\n"
    f"  General Knowledge                    : {g_ok}/4 (Base LLM Abstention: {g_abs}/4) | Wall Time: {time.time() - t0:.1f}s"
)