"""Explicit zero-cost generation runner with honest, durable attempt evidence."""
import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from .errors import InputError, Sketch2ShapeError
from .hf_provider import HuggingFaceProvider
from .pipeline import wait_for_mesh
from .preprocessing import MAX_UPLOAD_BYTES, prepare_sketch


async def generate_free(
    image_path: Path, output_dir: Path, *, backend: str = "trellis2",
    timeout: float = 600, seed: int = 0, progress=print,
) -> dict:
    if image_path.stat().st_size > MAX_UPLOAD_BYTES:
        raise InputError("Input exceeds 10 MiB.")
    data = image_path.read_bytes()
    started = time.perf_counter()
    prepared = prepare_sketch(data)
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "original.png").write_bytes(data)  # Actual encoding recorded below.
    (output_dir / "prepared.png").write_bytes(prepared.png)
    (output_dir / "edges.png").write_bytes(prepared.edges_png)
    provider = HuggingFaceProvider(backend)
    manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "provider": provider.name, "backend": backend, "space": provider.spec["space"],
        "reviewed_space_revision": provider.spec["revision"],
        "model": provider.model, "seed": seed,
        "authentication": "anonymous; saved and environment tokens explicitly disabled",
        "budget_inr": 0, "billing_enabled_by_application": False,
        "input_sha256": prepared.input_sha256,
        "prepared_sha256": prepared.prepared_sha256,
        "input_encoding": __import__("PIL.Image", fromlist=["open"]).open(__import__("io").BytesIO(data)).format,
        "refinement": "none; direct OpenCV-prepared sketch, no learned refinement",
        "status": "prepared", "stages": [],
    }

    def save() -> None:
        (output_dir / "attempt.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save()
    from .providers import ReconstructionRequest
    try:
        job = await provider.submit(ReconstructionRequest(prepared.png, provider.model, seed=seed))
        manifest["job_id"] = job.id
        manifest["status"] = "submitted"
        save()
        waiter = asyncio.create_task(wait_for_mesh(
            provider, job, timeout_seconds=timeout, poll_interval_seconds=2, require_texture=True))
        previous = None
        while not waiter.done():
            detail = provider.describe(job)
            if detail != previous:
                progress(f"Free Space: {detail['stage']}; queue rank: {detail['queue_rank']}")
                manifest["stages"].append({**detail, "elapsed_seconds": round(time.perf_counter() - started, 3)})
                save()
                previous = detail
            await asyncio.sleep(1)
        model, report = await waiter
        (output_dir / "model.glb").write_bytes(model)
        (output_dir / "mesh-report.json").write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        manifest["status"] = "validated"
        manifest["artifact_sha256"] = hashlib.sha256(model).hexdigest()
        manifest["mesh_report"] = report.to_dict()
        manifest["visual_review"] = "pending; validation is not a fidelity/quality score"
    except Sketch2ShapeError as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        progress(str(exc))
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"Local runner failure ({type(exc).__name__}); no successful output claimed."
        progress(manifest["error"])
    finally:
        manifest["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        provider.close()
    return manifest
