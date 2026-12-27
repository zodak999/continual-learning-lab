"""Kestrel v0.23.0 — Developer Continual-Learning API (OpenAI-Compatible + Async Jobs + Autonomous Decompose)."""
import json
import os
import re
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Union

import torch
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: Union[str, List[Dict[str, Any]]]


class ChatCompletionRequest(BaseModel):
    model: str = "kestrel"
    messages: List[ChatMessage] = Field(default_factory=list)
    message: Optional[str] = None
    stream: bool = False
    temperature: Optional[float] = 0.0
    max_tokens: Optional[int] = 200


class ForgetRequest(BaseModel):
    target: str


class DecomposeRequest(BaseModel):
    name: str
    signature: str
    spec: str
    examples: Optional[List[Dict[str, Any]]] = None
    force_decompose: bool = True


def _extract_user_text(req: ChatCompletionRequest) -> str:
    if req.message and req.message.strip():
        return req.message.strip()
    for msg in reversed(req.messages):
        if msg.role == "user":
            if isinstance(msg.content, str):
                return msg.content.strip()
            parts = [
                str(p.get("text", ""))
                for p in msg.content
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            return " ".join(parts).strip()
    return ""


def _stats_payload(brain, checkpoint_path: Optional[str]) -> Dict[str, Any]:
    c = brain.counts()
    total_p = brain.total_lora_params()
    linear_p = (c["facts"] + c["skills"]) * brain.per_ep_params
    comp = round(linear_p / max(1, total_p), 2) if (c["facts"] + c["skills"]) > 0 else 1.0
    vram_curr, vram_peak = 0.0, 0.0
    if torch.cuda.is_available() and getattr(brain, "device", "cpu") == "cuda":
        vram_curr = round(torch.cuda.memory_allocated() / (1024 ** 3), 2)
        vram_peak = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    disk_mb = (
        round(os.path.getsize(checkpoint_path) / (1024 * 1024), 2)
        if checkpoint_path and os.path.exists(checkpoint_path)
        else None
    )
    return {
        "version": "0.23.0",
        "model_id": brain.model_id,
        "load_in_4bit": bool(getattr(brain, "load_in_4bit", False)),
        "vram_allocated_gb": vram_curr,
        "vram_peak_gb": vram_peak,
        "counts": c,
        "active_lora_params": total_p,
        "linear_equiv_params": linear_p,
        "compression_ratio": comp,
        "checkpoint_path": checkpoint_path,
        "checkpoint_mb": disk_mb,
        "events": {
            "reconsolidation": getattr(brain, "reconsolidation_events", 0),
            "mitosis": getattr(brain, "mitosis_events", {"fact": 0, "code": 0}),
            "unlearning": getattr(brain, "unlearning_events", 0),
        },
        "facts": [
            {
                "topic": f["topic"],
                "question": f.get("question", ""),
                "owner": f"{f['owner'][0].upper()}#{f['owner'][1]}",
            }
            for f in brain.facts
        ],
        "skills": [
            {
                "name": s["name"],
                "sig": s.get("sig", f"def {s['name']}(...):"),
                "spec": s.get("spec", ""),
                "deps": list(s.get("deps") or []),
                "owner": f"{s['owner'][0].upper()}#{s['owner'][1]}",
            }
            for s in brain.skills
        ],
    }


def create_app(brain, checkpoint_path: Optional[str] = None, api_key: Optional[str] = None) -> FastAPI:
    app = FastAPI(title="Kestrel Continual-Learning API", version="0.23.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    gpu_lock = threading.Lock()
    jobs_lock = threading.Lock()
    jobs: Dict[str, Dict[str, Any]] = {}
    job_order: List[str] = []
    expected_key = api_key or os.environ.get("KESTREL_API_KEY")

    def _check_auth(authorization: Optional[str]):
        if not expected_key:
            return
        if not authorization or authorization.strip() != f"Bearer {expected_key}":
            raise HTTPException(status_code=401, detail="Invalid or missing Bearer API key.")

    def _spawn_job(kind: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
        job_id = f"job-{uuid.uuid4().hex[:16]}"
        now = time.time()
        entry = {
            "job_id": job_id,
            "kind": kind,
            "status": "queued",
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "result": None,
            "error": None,
        }
        with jobs_lock:
            jobs[job_id] = entry
            job_order.append(job_id)
            while len(job_order) > 80:
                old_id = job_order.pop(0)
                if jobs.get(old_id, {}).get("status") in ("done", "error"):
                    jobs.pop(old_id, None)

        def _worker():
            try:
                with gpu_lock:
                    with jobs_lock:
                        jobs[job_id]["status"] = "running"
                        jobs[job_id]["started_at"] = time.time()
                    res = fn()
                with jobs_lock:
                    jobs[job_id]["status"] = "done"
                    jobs[job_id]["finished_at"] = time.time()
                    jobs[job_id]["result"] = res
            except Exception as exc:
                with jobs_lock:
                    jobs[job_id]["status"] = "error"
                    jobs[job_id]["finished_at"] = time.time()
                    jobs[job_id]["error"] = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "kind": kind, "status": "queued"}

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "version": "0.23.0",
            "model": brain.model_id,
            "load_in_4bit": bool(getattr(brain, "load_in_4bit", False)),
            "async_jobs": True,
            "autonomous_decompose": hasattr(brain, "solve_and_learn_recursive"),
        }

    @app.get("/v1/models")
    def list_models(authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        return {
            "object": "list",
            "data": [
                {
                    "id": "kestrel",
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "kestrel",
                    "base_model": brain.model_id,
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest, authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        user_text = _extract_user_text(req)
        if not user_text:
            raise HTTPException(status_code=400, detail="Request must include at least one non-empty user message.")

        with gpu_lock:
            reply, trace = brain.chat(user_text)

        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        prompt_toks = len(user_text.split())
        comp_toks = len(reply.split())

        if not req.stream:
            return {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "total_tokens": prompt_toks + comp_toks},
                "kestrel": {
                    "gate": trace.get("gate", "N/A"),
                    "route": trace.get("route", "BASE"),
                    "action": trace.get("action", "CHAT"),
                    "events": trace.get("events", []),
                },
            }

        def _sse_stream():
            first = {
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": req.model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(first)}\n\n"
            for i, w in enumerate(reply.split(" ")):
                chunk = {
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": req.model,
                    "choices": [{"index": 0, "delta": {"content": w if i == 0 else f" {w}"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
            done = {
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": req.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(done)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_sse_stream(), media_type="text/event-stream")

    @app.post("/v1/kestrel/jobs/chat")
    def start_chat_job(req: ChatCompletionRequest, authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        user_text = _extract_user_text(req)
        if not user_text:
            raise HTTPException(status_code=400, detail="Request must include a non-empty user message.")

        def _run():
            reply, trace = brain.chat(user_text)
            return {
                "reply": reply,
                "trace": {
                    "gate": trace.get("gate", "N/A"),
                    "route": trace.get("route", "BASE"),
                    "action": trace.get("action", "CHAT"),
                    "events": trace.get("events", []),
                },
                "stats": _stats_payload(brain, checkpoint_path),
            }

        return _spawn_job("chat", _run)

    @app.post("/v1/kestrel/jobs/decompose")
    def start_decompose_job(req: DecomposeRequest, authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        fname = re.sub(r"[^a-zA-Z0-9_]", "_", req.name.strip()).strip("_")
        if not fname:
            raise HTTPException(status_code=400, detail="Valid function name is required.")

        def _run():
            cases = []
            for ex in (req.examples or []):
                if isinstance(ex, dict) and "args" in ex and "out" in ex:
                    args = ex["args"] if isinstance(ex["args"], list) else [ex["args"]]
                    cases.append((tuple(args), ex["out"]))
            ok, ev, details = brain.solve_and_learn_recursive(
                fname, req.signature.strip(), req.spec.strip(),
                train_cases=cases or None, force_decompose=req.force_decompose,
            )
            return {"ok": ok, "event": ev, "details": details, "stats": _stats_payload(brain, checkpoint_path)}

        return _spawn_job("decompose", _run)

    @app.post("/v1/kestrel/jobs/sleep")
    def start_sleep_job(authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)

        def _run():
            msg = brain.deep_sleep("API DEEP SLEEP")
            return {"status": "ok", "message": msg, "stats": _stats_payload(brain, checkpoint_path)}

        return _spawn_job("sleep", _run)

    @app.post("/v1/kestrel/jobs/forget")
    def start_forget_job(req: ForgetRequest, authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)

        def _run():
            ok, ev = brain.forget_memory(req.target)
            return {"ok": ok, "event": ev, "stats": _stats_payload(brain, checkpoint_path)}

        return _spawn_job("forget", _run)

    @app.get("/v1/kestrel/jobs/{job_id}")
    def get_job_status(job_id: str, authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        with jobs_lock:
            entry = jobs.get(job_id)
            if not entry:
                raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
            end_t = entry["finished_at"] or time.time()
            return {
                "job_id": entry["job_id"],
                "kind": entry["kind"],
                "status": entry["status"],
                "elapsed_sec": round(end_t - entry["created_at"], 1),
                "result": entry["result"],
                "error": entry["error"],
            }

    @app.get("/v1/kestrel/skill/{skill_name}")
    def inspect_skill(skill_name: str, authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        sk = next((s for s in brain.skills if s["name"] == skill_name), None)
        if not sk:
            raise HTTPException(status_code=404, detail=f"Skill '{skill_name}' not found.")
        with gpu_lock:
            code = brain.recall_skill_from_weights(sk)
        return {
            "name": sk["name"],
            "sig": sk.get("sig", ""),
            "spec": sk.get("spec", ""),
            "owner": f"{sk['owner'][0].upper()}#{sk['owner'][1]}",
            "deps": list(sk.get("deps") or []),
            "code": code or "# Unable to recall code from weights",
        }

    @app.get("/v1/kestrel/export")
    def export_checkpoint(authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        if not checkpoint_path:
            raise HTTPException(status_code=400, detail="No checkpoint_path configured.")
        if not os.path.exists(checkpoint_path):
            with gpu_lock:
                brain.save_brain(checkpoint_path, quiet_prefix="API-EXPORT")
        return FileResponse(
            checkpoint_path,
            media_type="application/octet-stream",
            filename=os.path.basename(checkpoint_path),
        )

    @app.get("/v1/kestrel/stats")
    def get_stats(authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        return _stats_payload(brain, checkpoint_path)

    @app.post("/v1/kestrel/sleep")
    def trigger_sleep(authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        with gpu_lock:
            msg = brain.deep_sleep("API DEEP SLEEP")
        return {"status": "ok", "message": msg, "stats": _stats_payload(brain, checkpoint_path)}

    @app.post("/v1/kestrel/forget")
    def trigger_forget(req: ForgetRequest, authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        with gpu_lock:
            ok, ev = brain.forget_memory(req.target)
        return {"ok": ok, "event": ev, "stats": _stats_payload(brain, checkpoint_path)}

    @app.post("/v1/kestrel/save")
    def trigger_save(authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        if not checkpoint_path:
            raise HTTPException(status_code=400, detail="No checkpoint_path configured on server.")
        with gpu_lock:
            mb = brain.save_brain(checkpoint_path, quiet_prefix="API-SAVE")
        return {"status": "ok", "path": checkpoint_path, "size_mb": round(mb, 2)}

    @app.post("/v1/kestrel/clear")
    def trigger_clear(authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        with gpu_lock:
            brain.history = []
        return {"status": "ok", "message": "Short-term chat buffer cleared; LoRA weights intact."}

    return app


def launch_kestrel_server(brain, checkpoint_path=None, host="0.0.0.0", port=8000, api_key=None):
    import uvicorn

    app = create_app(brain, checkpoint_path=checkpoint_path, api_key=api_key)
    print(f"[Kestrel API v0.23.0] Serving OpenAI + Async Decompose API at http://{host}:{port}/v1", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="info")
