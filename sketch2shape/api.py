"""Local studio with manual handoff and opt-in HTTP GPU generation."""
import asyncio
import base64
from dataclasses import asdict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from contextlib import asynccontextmanager
from .generation import manager as generation_manager


@asynccontextmanager
async def lifespan(app):
    try:
        yield
    finally:
        await generation_manager.shutdown()

from .config import Settings
from .errors import InputError
from .preprocessing import MAX_UPLOAD_BYTES, prepare_sketch, validate_prompt

app = FastAPI(title="Sketch2Shape AI", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    settings = Settings.from_env()
    return {
        "status": "ok", "preprocessing": "available",
        "reconstruction": "unavailable", "provider": settings.provider,
        "reason": "Local inference is unavailable; optional HTTP GPU integration requires a separately deployed, verified service.",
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


# Independent manual-GPU application routes; existing utility routes remain stable.
from .app_routes import router as application_router
app.include_router(application_router, prefix="/api")
from .generation_routes import router as generation_router
app.include_router(generation_router, prefix="/api")

from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
_frontend = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if _frontend.is_dir():
    app.mount("/ui", StaticFiles(directory=_frontend, html=True), name="studio")

@app.get("/", include_in_schema=False)
def studio_redirect():
    return RedirectResponse("/ui/")
