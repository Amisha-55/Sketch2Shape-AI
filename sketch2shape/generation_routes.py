"""Generation API, isolated from the preserved manual handoff routes."""
from urllib.parse import urlsplit
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from .errors import InputError
from .generation import GPUError, get_manager
from .preprocessing import MAX_UPLOAD_BYTES

router = APIRouter(prefix="/generate")


@router.post("", status_code=202)
async def generate(request: Request, image: UploadFile = File(...), prompt: str = Form(""), service=Depends(get_manager)):
    try:
        origin = request.headers.get("origin")
        if origin:
            try:
                parsed = urlsplit(origin)
                allowed = (parsed.hostname == request.url.hostname and parsed.scheme in {"http", "https"}
                           and parsed.port in {request.url.port or (443 if request.url.scheme == "https" else 80), 5173})
            except ValueError:
                allowed = False
            if not allowed:
                raise HTTPException(403, "Cross-origin generation requests are refused.")
        return await service.create(await image.read(MAX_UPLOAD_BYTES + 1), prompt)
    except InputError as exc:
        raise HTTPException(422, str(exc)) from exc
    except GPUError as exc:
        raise HTTPException(503, str(exc)) from exc
    finally:
        await image.close()


@router.get("/{job_id}/status")
def status(job_id: str, service=Depends(get_manager)):
    if job_id not in service.jobs:
        raise HTTPException(404, "Generation job not found (server restarts lose job state).")
    return dict(service.jobs[job_id])


@router.get("/{job_id}/files/{filename}")
def artifact(job_id: str, filename: str, service=Depends(get_manager)):
    if filename not in {"model.glb", "model.obj"}:
        raise HTTPException(404, "Artifact not found.")
    record = service.jobs.get(job_id)
    if not record or record["status"] != "completed":
        raise HTTPException(404, "Completed result not available.")
    path = service.root / job_id / filename
    if not path.is_file():
        raise HTTPException(404, "Artifact not available.")
    return FileResponse(path, media_type="model/gltf-binary" if filename.endswith("glb") else "text/plain",
                        filename=filename, headers={"X-Content-Type-Options": "nosniff"})
