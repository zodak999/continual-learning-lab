import gc
import os
import re
import subprocess
import sys
import time
import torch

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

for _mod in list(sys.modules):
    if _mod == "kestrel" or _mod.startswith("kestrel."):
        del sys.modules[_mod]

try:
    from datasets import load_dataset
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets"])
    from datasets import load_dataset

from kestrel import KestrelAgent, inspect_mbpp_function, verify_asserts

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
BRAIN_PATH = "kestrel_v16_mbpp48_3b.pt"
TARGET_TASKS = 48
WAVE_SIZE = 6  # 8 Continual Waves x 6 External MBPP Tasks


def make_unseen_keyword_free_queries_batch(agent, tasks):
    """Batched generation of unseen natural user queries with ZERO mention of function names."""
    agent.controller.mode = "base"
    agent.controller.active_idx = -1
    chats = []
    for t in tasks:
        clean_p = re.sub(rf"\b{re.escape(t['name'])}\b", "this operation", t["prompt"], flags=re.IGNORECASE)
        chats.append(agent.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "Rewrite the programming request as one natural, concise user question using different wording. Output ONLY the rewritten sentence."},
                {"role": "user", "content": f"Rewrite without ever mentioning '{t['name']}':\n{clean_p}"},
            ],
            tokenize=False, add_generation_prompt=True,
        ))

    queries = []
    old_side = agent.tokenizer.padding_side
    try:
        agent.tokenizer.padding_side = "left"
        for s_i in range(0, len(chats), agent.gen_batch_size):
            c_chunk = chats[s_i:s_i + agent.gen_batch_size]
            t_chunk = tasks[s_i:s_i + agent.gen_batch_size]
            inputs = agent.tokenizer(c_chunk, return_tensors="pt", padding=True).to(agent.device)
            with torch.no_grad():
                out_ids = agent.model.generate(
                    **inputs, max_new_tokens=64, do_sample=False,
                    eos_token_id=agent.tokenizer.eos_token_id, pad_token_id=agent.tokenizer.pad_token_id,
                )
            decoded = agent.tokenizer.batch_decode(out_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for raw, t in zip(decoded, t_chunk):
                first_ln = raw.strip().split("\n")[0]
                queries.append(re.sub(rf"\b{re.escape(t['name'])}\b", "the helper", first_ln, flags=re.IGNORECASE).strip())
    finally:
        agent.tokenizer.padding_side = old_side
    return queries


# ==============================================================================
# STEP 1: LOAD 48 VERIFIED EXTERNAL MBPP TASKS (google-research-datasets/mbpp)
# ==============================================================================
print("Loading external benchmark: google-research-datasets/mbpp (sanitized/test)...", flush=True)
ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")

mbpp_tasks = []
seen_names = set()
for row in ds:
    test_list = list(row.get("test_list") or [])
    test_imports = list(row.get("test_imports") or [])
    if len(test_list) < 3:
        continue
    fname, sig = inspect_mbpp_function(row["code"], test_list, max_lines=20)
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

print(f"Selected {len(mbpp_tasks)} external MBPP tasks across {len(mbpp_tasks) // WAVE_SIZE} waves!\n", flush=True)

# ==============================================================================
# STEP 2: 8-WAVE CONTINUAL STREAM + GENERALIZATION-GATED RANK-1 MITOSIS ON 3B
# ==============================================================================
torch.manual_seed(42)
t0 = time.time()

agent = KestrelAgent(
    model_id=MODEL_ID,
    episodic_rank=8,
    lobe_rank=1,               # 230,400 params/lobe (0.0075% of 3.09B)
    sleep_budget_epochs=20,    # Triggers genuine Mitosis when generalization saturates!
    mitosis_child_epochs=38,
    lr_episodic=1.6e-3,
    lr_lobe=2.8e-3,
)

# Baseline 0: Frozen 3B Base LLM (Spec-Free on unseen 6th phrasing)
base_res = agent.eval_skills_spec_free_batch(mbpp_tasks, spec_key="all_spec", force_owner=("base", -1))
base_sf = sum(int(p == tot) for p, tot, _, _ in base_res)
print(f"Baseline 0 — Frozen 3B Base LLM (Spec-Free Recall) -> {base_sf}/{len(mbpp_tasks)} tasks solved\n", flush=True)

solved_tasks = []
base_full_pass1 = 0
wake_hidden_solved = 0
w1_solved_after_ds1 = 0
w1_count = 0

num_waves = (len(mbpp_tasks) + WAVE_SIZE - 1) // WAVE_SIZE
for w_idx in range(num_waves):
    wave = mbpp_tasks[w_idx * WAVE_SIZE : (w_idx + 1) * WAVE_SIZE]
    print(f"=== EXTERNAL MBPP WAVE {w_idx + 1}/{num_waves} ({len(wave)} tasks | 0 ground-truth code!) ===", flush=True)
    for task in wave:
        ok, code, tries, pass1 = agent.learn_skill(
            task["name"], task["sig"], task["prompt"], task["train_spec"], retry_rounds=3, batch_k=4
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

    agent.deep_sleep(f"MBPP-3B WAVE {w_idx + 1}")

    # Fast batched retention audit on unseen 6th phrasing
    wave_eval = agent.eval_skills_spec_free_batch(solved_tasks, spec_key="all_spec")
    w_all_ok = sum(int(p == tot) for p, tot, _, _ in wave_eval)
    if w_idx == 0:
        w1_solved_after_ds1 = w_all_ok
    print(
        f"After WAVE {w_idx + 1}: {agent.num_lobes()} Rank-1 Lobe(s) ({agent.total_lora_params():,} params, "
        f"{agent.mitosis_events} mitosis split(s)) -> {w_all_ok}/{len(solved_tasks)} "
        f"({100.0 * w_all_ok / max(1, len(solved_tasks)):.1f}%) pass ALL asserts spec-free!\n",
        flush=True,
    )

# ==============================================================================
# STEP 3: FINAL DUAL AUDIT (UNSEEN TEST PHRASING + KEYWORD-FREE SEMANTIC ROUTING)
# ==============================================================================
print("=== FINAL 48-TASK 3B FRONTIER AUDIT (UNSEEN TEST PHRASING + KEYWORD-FREE ROUTING!) ===", flush=True)
final_all = agent.eval_skills_spec_free_batch(solved_tasks, spec_key="all_spec")
final_hid = agent.eval_skills_spec_free_batch(solved_tasks, spec_key="hidden_spec")
kf_queries = make_unseen_keyword_free_queries_batch(agent, solved_tasks)
kf_eval = agent.eval_skills_keyword_free_batch(kf_queries, solved_tasks, spec_key="all_spec")

sf_all_pass, sf_hidden_pass, w1_final_pass = 0, 0, 0
intent_route_hits, intent_exec_hits = 0, 0
lobe_counts = {}

for i, task in enumerate(solved_tasks):
    ap, at, owner, _ = final_all[i]
    hp, ht, _, _ = final_hid[i]
    r_ok, ip, it, got_name, _, sc, bg, tau = kf_eval[i]

    ok_all = (ap == at)
    ok_hid = (hp == ht)
    sf_all_pass += int(ok_all)
    sf_hidden_pass += int(ok_hid)
    if i < w1_count:
        w1_final_pass += int(ok_all)
    lobe_counts[owner[1]] = lobe_counts.get(owner[1], 0) + 1
    intent_route_hits += int(r_ok)
    intent_exec_hits += int(r_ok and ip == it)

    status = "OK" if (ok_all and r_ok) else "CHECK"
    print(
        f"  [{status:<5}] MBPP#{task['task_id']:<3} `{task['name']:<24}` | SpecFree: {ap}/{at} (hid {hp}/{ht}) | "
        f"KW-Free: {'HIT' if r_ok else f'MISS({got_name})':<14} (sc={sc:.2f}) | LOBE #{owner[1]}",
        flush=True,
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
    ans, owner, _, _, _, _ = agent.answer_general(q)
    g_ok += int(tr.lower() in ans.lower())
    g_abs += int(owner[0] == "base")

# Cold-Boot Persistence Proof
print("\n=== COLD-BOOT PERSISTENCE PROOF ===", flush=True)
disk_mb = agent.save_brain(BRAIN_PATH)
agent.wipe_memory()
agent.load_brain(BRAIN_PATH)
reload_eval = agent.eval_skills_spec_free_batch(solved_tasks, spec_key="all_spec")
reload_all = sum(int(p == tot) for p, tot, _, _ in reload_eval)

n_solved = max(1, len(solved_tasks))
print(
    f"\n========================================================================\n"
    f"KESTREL-16 FRONTIER REPORT ({MODEL_ID} | {len(mbpp_tasks)} external MBPP tasks)\n"
    f"========================================================================\n"
    f"  Frozen 3B Base (Spec-Free)            : {base_sf}/{len(mbpp_tasks)}\n"
    f"  Frozen 3B Base (Full-Prompt Pass@1)   : {base_full_pass1}/{len(mbpp_tasks)} generalized to unseen hidden assert\n"
    f"  Kestrel Parallel Wake Self-Play       : {wake_hidden_solved}/{len(mbpp_tasks)} generalized to unseen hidden ({len(solved_tasks)}/{len(mbpp_tasks)} solved train)\n"
    f"  Compressed Spec-Free (Unseen Test Q)  : {sf_all_pass}/{len(solved_tasks)} all asserts ({100.0 * sf_all_pass / n_solved:.1f}%) | Hidden: {sf_hidden_pass}/{len(solved_tasks)}\n"
    f"  Keyword-Free Semantic Intent Routing  : {intent_route_hits}/{len(solved_tasks)} routed ({100.0 * intent_route_hits / n_solved:.1f}%) | End-to-End Exec: {intent_exec_hits}/{len(solved_tasks)}\n"
    f"  Cold-Boot Reload Verified             : {reload_all}/{len(solved_tasks)} ({disk_mb:.2f} MB on disk)\n"
    f"  Wave-1 BWT                            : {bwt:+.1f}%\n"
    f"  Procedural Cortical Mitosis           : {agent.mitosis_events} split(s) -> {agent.num_lobes()} Rank-1 Lobes {dict(sorted(lobe_counts.items()))}\n"
    f"  Parameter Compression                 : {agent.total_lora_params():,} params vs {linear_p:,} linear ({comp_ratio:.1f}x smaller!)\n"
    f"  General Knowledge (Semantic Abstain)  : {g_ok}/4 (Base LLM Abstention: {g_abs}/4)\n"
    f"  Total Wall Time                       : {time.time() - t0:.1f}s",
    flush=True,
)

del agent
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()