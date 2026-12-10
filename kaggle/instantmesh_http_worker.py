"""Opt-in authenticated HTTP wrapper for the final InstantMesh helper bundle.
Never installs packages/downloads weights. Bind to loopback unless behind trusted HTTPS.
"""
import asyncio
from contextlib import asynccontextmanager
import hashlib
import importlib.util
import os
from pathlib import Path
import secrets
import sys
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse

# The private helper directory is printed by final notebook section 2.
HELPERS = Path(os.environ.get("INSTANTMESH_HELPER_DIR", "/missing-helper-bundle")).resolve()
KEY = os.environ.get("GPU_INFERENCE_API_KEY", "")
jobs = {}
tasks = set()
lock = asyncio.Semaphore(1)
F = None


@asynccontextmanager
async def lifespan(app):
    global F
    if os.environ.get("GPU_WORKER_ENABLE_INFERENCE") != "1":
        raise RuntimeError("Explicit GPU_WORKER_ENABLE_INFERENCE=1 approval required.")
    if len(KEY) < 32 or not KEY.isascii() or any(c.isspace() for c in KEY):
        raise RuntimeError("Configure a strong worker API key securely.")
    if not (HELPERS / "instantmesh_final.py").is_file():
        raise RuntimeError("Set INSTANTMESH_HELPER_DIR to verified final notebook helper bundle.")
    sys.path.insert(0, str(HELPERS))
    spec = importlib.util.spec_from_file_location("s2s_http_final", HELPERS / "instantmesh_final.py")
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    F.im.ensure_kaggle()
    F._ready()  # Notebook environment and weights verification must already have completed.
    yield
    pending = list(tasks)
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


app = FastAPI(title="Sketch2Shape GPU worker", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)


def authorize(authorization: str = Header("")):
    if not KEY or not secrets.compare_digest(authorization, "Bearer " + KEY):
        raise HTTPException(401, "Authentication required.")


async def execute(identifier, image, prompt):
    record = jobs[identifier]
    try:
        async with lock:
            record.update(status="processing", stage="preprocessing")
            # No guessed foreground, refinement or prompt application. Opaque sketches need
            # a separately verified refinement/segmentation stage before this worker.
            def prepare():
                from PIL import Image
                with Image.open(image) as source:
                    alpha = source.convert("RGBA").getchannel("A")
                    if alpha.getextrema()[0] == 255 or alpha.getextrema()[1] == 0:
                        raise ValueError("A reviewed isolated PNG with usable transparency is required; sketch refinement is unverified.")
                preview = F.prepare(image)
                import json
                evidence = json.loads((preview / "input.json").read_text())
                if evidence.get("foreground_method") != "provided_alpha":
                    raise ValueError("Foreground validation refused automatic segmentation.")
                return preview
            preview = await asyncio.to_thread(prepare)
            record["stage"] = "multiview"
            run = await asyncio.to_thread(F.multiview, preview, image, True)
            record["stage"] = "reconstruction"
            await asyncio.to_thread(F.reconstruct, run, True)
            record["stage"] = "export"
            artifacts = {ext: F.im.sha_file(run / ("model." + ext)) for ext in ("glb", "obj")}
            record.update(status="completed", artifacts=artifacts, output=str(run))
    except asyncio.CancelledError:
        record.update(status="failed", error="Worker stopped; inspect GPU process before retrying.")
        raise
    except Exception as exc:
        # Detailed inference diagnostics stay in existing run logs, not public status.
        record.update(status="failed", error="GPU pipeline/foreground validation failed; inspect worker logs.")
        print("Worker job failed:", identifier, type(exc).__name__, flush=True)


@app.get("/health", dependencies=[Depends(authorize)])
def health():
    return {"status": "ready", "inference_enabled": True, "refinement_verified": False, "foreground": "reviewed_alpha_required"}


@app.post("/jobs", dependencies=[Depends(authorize)], status_code=202)
async def submit(image: UploadFile = File(...), prompt: str = Form("")):
    try:
        from sketch2shape.preprocessing import decode_image, validate_prompt, MAX_UPLOAD_BYTES
        data = await image.read(MAX_UPLOAD_BYTES + 1)
        decode_image(data)
        validate_prompt(prompt)
        if sum(j["status"] in {"queued", "processing"} for j in jobs.values()) >= 4:
            raise HTTPException(429, "GPU queue full.")
        identifier = uuid4().hex
        directory = F.ROOT / "http-inputs" / identifier
        directory.mkdir(parents=True, exist_ok=False)
        path = directory / "input.png"
        path.write_bytes(data)
        jobs[identifier] = {"job_id": identifier, "status": "queued", "stage": "preprocessing",
            "input_sha256": hashlib.sha256(data).hexdigest(), "prompt_applied": False, "artifacts": {}, "error": None}
        task = asyncio.create_task(execute(identifier, path, prompt))
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return {"job_id": identifier, "status": "queued"}
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(422, "Invalid input image/prompt.") from None
    finally:
        await image.close()


@app.get("/jobs/{identifier}", dependencies=[Depends(authorize)])
def status(identifier: str):
    if identifier not in jobs:
        raise HTTPException(404, "Job not found.")
    return {k: v for k, v in jobs[identifier].items() if k != "output"}


@app.get("/jobs/{identifier}/files/{filename}", dependencies=[Depends(authorize)])
def artifact(identifier: str, filename: str):
    record = jobs.get(identifier)
    if not record or record["status"] != "completed" or filename not in {"model.glb", "model.obj"}:
        raise HTTPException(404, "Completed artifact not found.")
    return FileResponse(Path(record["output"]) / filename, filename=filename)
