"""Kestrel v0.23.0 — 24/7 Scale-to-Zero Serverless GPU Deployment on Modal.

Deploy from repo root:
    pip install modal
    modal setup
    modal deploy modal_app.py

Optional secrets:
    modal secret create kestrel-secrets KESTREL_API_KEY=your-secret HF_TOKEN=hf_xxx
"""
import os
import modal

APP_NAME = "kestrel-continual-engine"
MODEL_ID = os.environ.get("KESTREL_MODEL_ID", "Qwen/Qwen3-14B")
GPU_TYPE = os.environ.get("KESTREL_GPU", "L4")
CKPT_FILE = "/brains/kestrel_live_14b.pt"

app = modal.App(APP_NAME)

hf_cache = modal.Volume.from_name("kestrel-hf-cache", create_if_missing=True)
brains_vol = modal.Volume.from_name("kestrel-brains", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.51.0",
        "accelerate>=0.34.0",
        "bitsandbytes>=0.45.0",
        "fastapi>=0.115.0",
        "uvicorn>=0.30.0",
        "pydantic>=2.7.0",
        "scikit-learn>=1.5.0",
        "numpy>=1.26.0",
        "huggingface_hub>=0.26.0",
    )
    .env({
        "HF_HOME": "/hf-cache",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir("kestrel", remote_path="/root/kestrel")
    .add_local_file("kestrel_server.py", remote_path="/root/kestrel_server.py")
)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    volumes={"/hf-cache": hf_cache, "/brains": brains_vol},
    timeout=900,
    scaledown_window=300,  # Scale to $0 after 5 min idle
    max_containers=1,      # Single stateful brain writer per deployment
)
@modal.concurrent(max_inputs=16)  # Allow fast polling alongside active GPU jobs
@modal.asgi_app()
def fastapi_app():
    import sys
    sys.path.insert(0, "/root")

    from kestrel.brain import KestrelBrain
    from kestrel_server import create_app

    os.makedirs("/brains", exist_ok=True)
    brain = KestrelBrain(
        model_id=MODEL_ID,
        checkpoint_path=CKPT_FILE,
        load_in_4bit=True,
    )
    if os.path.exists(CKPT_FILE) and not brain.facts and not brain.skills:
        brain.load_brain(CKPT_FILE)

    # Ensure Modal Volume commits persisted .pt files after every save
    orig_save = brain.save_brain

    def _save_and_commit(path, quiet_prefix="MODAL-SAVE"):
        mb = orig_save(path, quiet_prefix=quiet_prefix)
        brains_vol.commit()
        return mb

    brain.save_brain = _save_and_commit
    return create_app(
        brain,
        checkpoint_path=CKPT_FILE,
        api_key=os.environ.get("KESTREL_API_KEY"),
    )
