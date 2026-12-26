import gc
import re
import subprocess
import sys
import time
import torch

# Ensure fresh import of kestrel v0.15.0 even without a Colab restart
for _mod in list(sys.modules):
    if _mod == "kestrel" or _mod.startswith("kestrel."):
        del sys.modules[_mod]

try:
    from datasets import load_dataset
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets"])
    from datasets import load_dataset

from kestrel import KestrelAgent, inspect_mbpp_function, verify_asserts

BRAIN_PATH = "kestrel_v15_mbpp24.pt"
TARGET_TASKS = 24
WAVE_SIZE = 4


def make_unseen_keyword_free_query(agent, task_prompt, func_name):
    """Create a fresh, unseen user query describing the task with ZERO mention of `func_name`."""
    agent.controller.mode = "base"
    agent.controller.active_idx = -1
    clean_p = re.sub(rf"\b{re.escape(func_name)}\b", "this operation", task_prompt, flags=re.IGNORECASE)
    chat = agent.tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "Rewrite the programming request as one natural, concise user question using different wording. Output ONLY the rewritten sentence."},
            {"role": "user", "content": f"Rewrite without ever mentioning '{func_name}':\n{clean_p}"},
        ],
        tokenize=False, add_generation_prompt=True,
    )
    inputs = agent.tokenizer(chat, return_tensors="pt").to(agent.device)
    with torch.no_grad():
        out_ids = agent.model.generate(
            **inputs, max_new_tokens=64, do_sample=False,
            eos_token_id=agent.tokenizer.eos_token_id, pad_token_id=agent.tokenizer.pad_token_id,
        )
    rewritten = agent.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0]
    return re.sub(rf"\b{re.escape(func_name)}\b", "the helper", rewritten, flags=re.IGNORECASE).strip()


# ==============================================================================
# STEP 1: LOAD 24 VERIFIED EXTERNAL MBPP TASKS (google-research-datasets/mbpp)
# ==============================================================================
print("Loading external benchmark: google-research-datasets/mbpp (sanitized/test)...")
ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")

mbpp_tasks = []
seen_names = set()
for row in ds:
    test_list = list(row.get("test_list") or [])
    test_imports = list(row.get("test_imports") or [])
    if len(test_list) < 3:
        continue
    fname, sig = inspect_mbpp_function(row["code"], test_list, max_lines=18)
    if not fname or len(fname) < 3 or fname in seen_names:
        continue
    p_ref, t_ref, _ = verify_asserts(row["code"], fname, test_list, test_imports=test_imports)
    if p_ref != t_ref:
        continue

    seen_names.add(fname)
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

print(f"Selected {len(mbpp_tasks)} external MBPP tasks across {len(mbpp_tasks) // WAVE_SIZE} waves!\n")

# ==============================================================================
# STEP 2: 6-WAVE CONTINUAL STREAM + RANK-1 PROCEDURAL CORTICAL MITOSIS
# ==============================================================================
torch.manual_seed(42)
t0 = time.time()

agent = KestrelAgent(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    episodic_rank=8,
    lobe_rank=1,               # 136,192 params/lobe (0.0088% of base) -> forces genuine Mitosis!
    sleep_budget_epochs=22,
    mitosis_child_epochs=42,
    lr_episodic=1.8e-3,
    lr_lobe=3.0e-3,
    micro_batch_size=4,
    gen_batch_size=12,
)

# Baseline 0: Frozen 1.5B Base LLM (Spec-Free on unseen phrasing)
base_prompts = [f"Code the Python skill named {t['name']}." for t in mbpp_tasks]
base_names = [t["name"] for t in mbpp_tasks]
base_codes = agent.generate_code_batch(base_prompts, base_names, ("base", -1))
base_sf = sum(
    int(verify_asserts(c, t["name"], t["all_spec"]["lines"], test_imports=t["all_spec"]["imports"])[0] == len(t["all_spec"]["lines"]))
    for c, t in zip(base_codes, mbpp_tasks)
)
print(f"Baseline 0 — Frozen 1.5B Base LLM (Spec-Free Recall) -> {base_sf}/{len(mbpp_tasks)} tasks solved\n")

solved_tasks = []
base_full_pass1 = 0
wake_hidden_solved = 0
w1_solved_after_ds1 = 0
w1_count = 0

num_waves = (len(mbpp_tasks) + WAVE_SIZE - 1) // WAVE_SIZE
for w_idx in range(num_waves):
    wave = mbpp_tasks[w_idx * WAVE_SIZE : (w_idx + 1) * WAVE_SIZE]
    print(f"=== EXTERNAL MBPP WAVE {w_idx + 1}/{num_waves} ({len(wave)} tasks | 0 ground-truth code!) ===")
    for task in wave:
        ok, code, tries, pass1 = agent.learn_skill(
            task["name"], task["sig"], task["prompt"], task["train_spec"], max_attempts=14
        )
        if ok:
            hp, ht, _ = verify_asserts(code, task["name"], task["hidden_spec"]["lines"], test_imports=task["hidden_spec"]["imports"])
            if hp == ht:
                wake_hidden_solved += 1
                if pass1:
                    base_full_pass1 += 1
            solved_tasks.append(task)
            if w_idx == 0:
                w1_count += 1

    agent.deep_sleep(f"MBPP WAVE {w_idx + 1}")

    # Track retention after each wave
    w_all_ok = sum(
        int(agent.eval_skill_spec_free(t["name"], t["all_spec"])[0] == len(t["all_spec"]["lines"]))
        for t in solved_tasks
    )
    if w_idx == 0:
        w1_solved_after_ds1 = w_all_ok
    print(
        f"After WAVE {w_idx + 1}: {agent.num_lobes()} Rank-1 Lobe(s) ({agent.total_lora_params():,} params, "
        f"{agent.mitosis_events} mitosis split(s)) -> {w_all_ok}/{len(solved_tasks)} pass ALL asserts spec-free!\n"
    )

# ==============================================================================
# STEP 3: FINAL DUAL AUDIT (UNSEEN-PHRASING SPEC-FREE + KEYWORD-FREE SEMANTIC)
# ==============================================================================
print("=== FINAL 24-TASK EXTERNAL MBPP AUDIT (SPEC-FREE + KEYWORD-FREE SEMANTIC ROUTING!) ===")
sf_all_pass, sf_hidden_pass, w1_final_pass = 0, 0, 0
intent_route_hits, intent_exec_hits = 0, 0
lobe_counts = {}

for i, task in enumerate(solved_tasks):
    # Audit A: Unseen 4th phrasing (Name-routed)
    ap, at, owner, _, _ = agent.eval_skill_spec_free(task["name"], task["all_spec"])
    hp, ht, _, _, _ = agent.eval_skill_spec_free(task["name"], task["hidden_spec"])
    ok_all = (ap == at)
    ok_hid = (hp == ht)
    sf_all_pass += int(ok_all)
    sf_hidden_pass += int(ok_hid)
    if i < w1_count:
        w1_final_pass += int(ok_all)
    lobe_counts[owner[1]] = lobe_counts.get(owner[1], 0) + 1

    # Audit B: Unseen Keyword-Free Semantic Intent Query (ZERO function name!)
    kf_q = make_unseen_keyword_free_query(agent, task["prompt"], task["name"])
    r_ok, ip, it, got_name, _, sc, bg, tau = agent.eval_skill_keyword_free(kf_q, task["name"], task["all_spec"])
    intent_route_hits += int(r_ok)
    intent_exec_hits += int(r_ok and ip == it)

    print(
        f"  MBPP#{task['task_id']:<3} `{task['name']:<24}` | SpecFree: {ap}/{at} (hid {hp}/{ht}) | "
        f"KW-Free Intent: {'HIT' if r_ok else f'MISS({got_name})':<12} (sc={sc:.2f}) | LOBE #{owner[1]}"
    )

bwt = ((w1_final_pass - w1_solved_after_ds1) / max(1, w1_count)) * 100.0
linear_p = len(solved_tasks) * agent.per_ep_params
comp_ratio = linear_p / max(1, agent.total_lora_params())

# General Knowledge Non-Interference (via Keyword-Free Semantic Intent Router!)
GEN_EXAM = [
    ("What is the capital of France?", "Paris"),
    ("What is 15 + 27?", "42"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What chemical element has the symbol O?", "Oxygen"),
]
g_ok, g_abs = 0, 0
for q, tr in GEN_EXAM:
    ans, owner, _, _, _, _ = agent.answer_general(q)
    g_ok += int(tr.lower() in ans.lower())
    g_abs += int(owner[0] == "base")

# Cold-Boot Persistence Proof
print("\n=== COLD-BOOT PERSISTENCE PROOF ===")
disk_mb = agent.save_brain(BRAIN_PATH)
agent.wipe_memory()
agent.load_brain(BRAIN_PATH)
reload_all = sum(
    int(agent.eval_skill_spec_free(t["name"], t["all_spec"])[0] == len(t["all_spec"]["lines"]))
    for t in solved_tasks
)

n_solved = max(1, len(solved_tasks))
print(
    f"\n======================================================================\n"
    f"KESTREL-15 EXTERNAL MBPP SCALE REPORT ({len(mbpp_tasks)} streamed tasks, 0 ref code)\n"
    f"======================================================================\n"
    f"  Frozen 1.5B Base (Spec-Free)          : {base_sf}/{len(mbpp_tasks)}\n"
    f"  Frozen 1.5B Base (Full-Prompt Pass@1) : {base_full_pass1}/{len(mbpp_tasks)} generalized to unseen hidden assert\n"
    f"  Kestrel Wake Self-Play Discovery      : {wake_hidden_solved}/{len(mbpp_tasks)} generalized to unseen hidden ({len(solved_tasks)}/{len(mbpp_tasks)} solved train)\n"
    f"  Compressed Spec-Free (Unseen Phrasing): {sf_all_pass}/{len(solved_tasks)} all asserts ({100.0 * sf_all_pass / n_solved:.1f}%) | Hidden: {sf_hidden_pass}/{len(solved_tasks)}\n"
    f"  Keyword-Free Semantic Intent Routing  : {intent_route_hits}/{len(solved_tasks)} routed ({100.0 * intent_route_hits / n_solved:.1f}%) | End-to-End Exec: {intent_exec_hits}/{len(solved_tasks)}\n"
    f"  Cold-Boot Reload Verified             : {reload_all}/{len(solved_tasks)} ({disk_mb:.2f} MB on disk)\n"
    f"  Wave-1 BWT                            : {bwt:+.1f}%\n"
    f"  Procedural Cortical Mitosis           : {agent.mitosis_events} split(s) -> {agent.num_lobes()} Rank-1 Lobes {dict(sorted(lobe_counts.items()))}\n"
    f"  Parameter Compression                 : {agent.total_lora_params():,} params vs {linear_p:,} linear ({comp_ratio:.1f}x smaller!)\n"
    f"  General Knowledge (Semantic Abstain)  : {g_ok}/4 (Base LLM Abstention: {g_abs}/4)\n"
    f"  Total Wall Time                       : {time.time() - t0:.1f}s"
)

del agent
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()