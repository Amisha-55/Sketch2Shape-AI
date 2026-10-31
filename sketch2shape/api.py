"""Local utility API only. No reconstruction endpoint until a real adapter is verified."""
import asyncio
import base64
from dataclasses import asdict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .config import Settings
from .errors import InputError
from .preprocessing import MAX_UPLOAD_BYTES, prepare_sketch, validate_prompt

app = FastAPI(title="Sketch2Shape AI", version="0.1.0")


@app.get("/health")
def health() -> dict:
    settings = Settings.from_env()
    return {
        "status": "ok", "preprocessing": "available",
        "reconstruction": "unavailable", "provider": settings.provider,
        "reason": "No remote reconstruction adapter has been implemented or verified.",
    }


@app.post("/preprocess")
async def preprocess(image: UploadFile = File(...), prompt: str = Form("")) -> dict:
    try:
        text = validate_prompt(prompt)
        data = await image.read(MAX_UPLOAD_BYTES + 1)
        prepared = await asyncio.to_thread(prepare_sketch, data)
        metadata = asdict(prepared)
        metadata.pop("png")
        metadata.pop("edges_png")
        return {
            **metadata, "prompt": text,
            "prepared_png_base64": base64.b64encode(prepared.png).decode("ascii"),
            "edges_png_base64": base64.b64encode(prepared.edges_png).decode("ascii"),
            "reconstruction_performed": False,
        }
    except InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        await image.close()
