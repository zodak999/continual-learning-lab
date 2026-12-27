"""Kestrel v0.24.1 Developer SDK Quickstart.

Run on a single 12-24 GB GPU (T4, L4, RTX 3090/4090):
    pip install "git+https://github.com/zodak999/continual-learning-lab.git#egg=kestrel-agent[all]"
    python examples/quickstart.py
"""
from kestrel import KestrelBrain

# 1. Load any supported open-weight backbone in 4-bit NF4
brain = KestrelBrain(
    model_id="Qwen/Qwen3-14B",          # Also verified: Qwen2.5-7B, Gemma-4-12B, Qwen3-8B
    checkpoint_path="my_agent_brain.pt",
    load_in_4bit=True,
)

# 2. Teach persistent facts directly into Episodic Rank-8 LoRA weights
brain.chat("Remember that the MCU thermal ceiling is 85C.")

# 3. Teach sandbox-verified Python skills (supports CODE -> CODE recursive reuse)
brain.learn_skill(
    "c_to_f",
    "def c_to_f(c):",
    "Convert Celsius to Fahrenheit rounded to 2 decimals.",
    [((0,), 32.0), ((100,), 212.0)],
)

# 4. Autonomously decompose harder tasks into missing primitive helpers
brain.solve_and_learn_recursive(
    "thermal_margin_f",
    "def thermal_margin_f(curr_c, max_c):",
    "Convert curr_c and max_c to Fahrenheit via c_to_f and return round(max_f - curr_f, 2).",
    [((0, 100), 180.0), ((60, 85), 45.0)],
)

# 5. Deep Sleep: distill episodic slots into ~100x compressed Rank-2 Lobes & save .pt
brain.deep_sleep()

# 6. Full RAM wipe & cold-reload from portable .pt checkpoint
brain.wipe_memory()
brain.load_brain("my_agent_brain.pt")

# 7. Blind multi-lobe composition (FACT#0 -> CODE#0 -> CODE#0)
reply, trace = brain.chat(
    "What is the Fahrenheit thermal margin if the current MCU temp is 60C and max is the MCU thermal ceiling?"
)
print(reply)
print("Trace:", trace["route"], "|", trace["gate"])

# 8. Surgical weight-level unlearning
brain.chat("/forget thermal_cap")
