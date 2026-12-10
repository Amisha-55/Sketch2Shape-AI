"""Local application routes for honest manual GPU handoff and validated imports."""
import asyncio
import os
from pathlib import Path
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from .errors import InputError, MeshError, ProviderUnavailable
from .manual_provider import ManualKaggleProvider
from .preprocessing import MAX_UPLOAD_BYTES
from .mesh_validation import MAX_MESH_BYTES

router=APIRouter(prefix="/app")


def provider():
    return ManualKaggleProvider(Path(os.environ.get("SKETCH2SHAPE_DATA_DIR","outputs/app-jobs")))


@router.get("/capabilities")
def capabilities():
    return {"mode":"manual_gpu_handoff","preprocessing":True,"viewer":True,"exports":["glb","obj"],
            "live_generation":False,"controlnet_verified":False,"instantmesh_verified":False,
            "message":"Local preparation and model import work here. AI stages require an explicitly approved Kaggle GPU run."}


@router.post("/jobs",status_code=201)
async def create_job(image:UploadFile=File(...),prompt:str=Form("")):
    try:return await provider().create(await image.read(MAX_UPLOAD_BYTES+1),prompt)
    except (InputError,ProviderUnavailable) as exc:raise HTTPException(422,str(exc)) from exc
    finally:await image.close()


@router.get("/jobs/{identifier}")
def get_job(identifier:str):
    try:return provider().read(identifier)
    except InputError as exc:raise HTTPException(422,str(exc)) from exc
    except FileNotFoundError as exc:raise HTTPException(404,"Job not found.") from exc


@router.get("/jobs/{identifier}/request.zip")
def request_bundle(identifier:str):
    try:return Response(provider().bundle(identifier),media_type="application/zip",
                        headers={"Content-Disposition":'attachment; filename="sketch2shape-request.zip"'})
    except InputError as exc:raise HTTPException(422,str(exc)) from exc
    except FileNotFoundError as exc:raise HTTPException(404,"Job not found.") from exc


@router.post("/models",status_code=201)
async def import_model(model:UploadFile=File(...),identifier:str=Form(""),origin:str=Form("gpu_result")):
    try:
        extension=Path(model.filename or "").suffix.lower().lstrip(".")
        data=await model.read(MAX_MESH_BYTES+1)
        return await provider().import_model(data,extension,identifier=identifier or None,origin=origin)
    except (InputError,MeshError,ProviderUnavailable,ValueError) as exc:raise HTTPException(422,str(exc)) from exc
    except FileNotFoundError as exc:raise HTTPException(404,"Job not found.") from exc
    finally:await model.close()


@router.post("/jobs/{identifier}/refinement")
async def import_refinement(identifier:str,image:UploadFile=File(...)):
    try:return await provider().import_refinement(identifier,await image.read(MAX_UPLOAD_BYTES+1))
    except InputError as exc:raise HTTPException(422,str(exc)) from exc
    except FileNotFoundError as exc:raise HTTPException(404,"Job not found.") from exc
    finally:await image.close()


@router.get("/jobs/{identifier}/files/{filename}")
def get_file(identifier:str,filename:str):
    if filename not in {"original.png","prepared.png","edges.png","refined.png","model.glb","model.obj"}:
        raise HTTPException(404,"Artifact not found.")
    try:path=provider().directory(identifier)/filename
    except InputError as exc:raise HTTPException(422,str(exc)) from exc
    except FileNotFoundError as exc:raise HTTPException(404,"Job not found.") from exc
    if not path.is_file():raise HTTPException(404,"Artifact not found.")
    media={".png":"image/png",".glb":"model/gltf-binary",".obj":"text/plain"}[path.suffix]
    return FileResponse(path,media_type=media,filename=filename,headers={"X-Content-Type-Options":"nosniff"})
