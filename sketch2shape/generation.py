"""Single-process HTTP GPU integration. No inference substitutes or durable queue."""
import asyncio
from contextlib import suppress
from dataclasses import dataclass, field
import hashlib
from io import BytesIO
import os
from pathlib import Path
import re
import secrets
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from PIL import Image

from .errors import InputError
from .mesh_validation import MAX_MESH_BYTES, validate_mesh_bytes
from .preprocessing import MAX_UPLOAD_BYTES, decode_image, validate_prompt

STATES = {"queued", "processing", "completed", "failed"}
STAGES = {"preprocessing", "multiview", "reconstruction", "export"}


class GPUError(Exception):
    """Safe client-facing error; never includes credentials or remote response bodies."""


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}", value):
        raise GPUError("Invalid GPU job identifier.")
    return value


@dataclass(frozen=True)
class GPUConfig:
    url: str
    key: str = field(repr=False)

    @classmethod
    def from_env(cls):
        url = os.getenv("GPU_INFERENCE_URL", "").strip().rstrip("/")
        key = os.getenv("GPU_INFERENCE_API_KEY", "").strip()
        if not url or not key:
            raise GPUError("GPU service not configured. Use the manual GPU request/import fallback.")
        parsed = urlsplit(url)
        local = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        if parsed.username or parsed.password or parsed.query or parsed.fragment or not parsed.hostname:
            raise GPUError("Invalid GPU service URL.")
        if parsed.scheme != "https" and not (local and parsed.scheme == "http"):
            raise GPUError("GPU service requires HTTPS except on loopback.")
        if len(key) < 32 or not key.isascii() or any(c.isspace() for c in key):
            raise GPUError("GPU API key must contain at least 32 non-whitespace characters.")
        return cls(url, key)


class GPUInferenceClient:
    """Fixed same-origin endpoints; never fetch arbitrary remote artifact URLs."""
    def __init__(self, config, transport=None):
        self.config = config
        self.transport = transport

    def connection(self):
        return httpx.AsyncClient(base_url=self.config.url + "/", timeout=60,
            follow_redirects=False, trust_env=False, transport=self.transport,
            headers={"Authorization": "Bearer " + self.config.key})

    async def json(self, method, path, **kwargs):
        try:
            async with self.connection() as client:
                async with client.stream(method, path, **kwargs) as response:
                    if response.status_code >= 300:
                        raise GPUError(f"GPU service returned HTTP {response.status_code}.")
                    data = bytearray()
                    async for chunk in response.aiter_bytes():
                        data.extend(chunk)
                        if len(data) > 65536:
                            raise GPUError("GPU status response exceeded limit.")
                    import json
                    result = json.loads(data)
                    if not isinstance(result, dict):
                        raise GPUError("GPU service returned an invalid status.")
                    return result
        except (httpx.HTTPError, ValueError) as exc:
            raise GPUError("GPU service unavailable or returned invalid JSON.") from None

    async def submit(self, image_path, prompt):
        path = Path(image_path)
        with path.open("rb") as image:
            result = await self.json("POST", "jobs", files={"image": (path.name, image, "application/octet-stream")},
                                     data={"prompt": prompt})
        return safe_id(result.get("job_id"))

    async def get_status(self, remote_job_id):
        result = await self.json("GET", "jobs/" + safe_id(remote_job_id))
        if result.get("status") not in STATES or result.get("stage") not in STAGES:
            raise GPUError("GPU service returned an unknown state/stage.")
        return result

    async def get_result(self, remote_job_id, extension="glb"):
        if extension not in {"glb", "obj"}:
            raise GPUError("Unsupported artifact format.")
        try:
            async with self.connection() as client:
                async with client.stream("GET", f"jobs/{safe_id(remote_job_id)}/files/model.{extension}") as response:
                    if response.status_code != 200:
                        raise GPUError(f"GPU artifact returned HTTP {response.status_code}.")
                    data = bytearray()
                    async for chunk in response.aiter_bytes():
                        data.extend(chunk)
                        if len(data) > MAX_MESH_BYTES:
                            raise GPUError("GPU artifact exceeded size limit.")
                    return bytes(data)
        except httpx.HTTPError:
            raise GPUError("GPU artifact transfer failed.") from None


def validate_upload(data):
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise InputError("Upload a PNG/JPEG image up to 10 MiB.")
    decode_image(data)
    with Image.open(BytesIO(data)) as image:
        if image.format not in {"PNG", "JPEG"}:
            raise InputError("Generation accepts PNG/JPEG image content only.")


class GenerationManager:
    def __init__(self, root=None, client_factory=None, poll_seconds=2, timeout=1800):
        self.root = Path(root or os.getenv("SKETCH2SHAPE_DATA_DIR", "outputs/app-jobs")) / "generation"
        self.client_factory = client_factory or (lambda: GPUInferenceClient(GPUConfig.from_env()))
        self.poll_seconds = poll_seconds
        self.timeout = timeout
        self.jobs = {}
        self.tasks = set()
        self.lock = asyncio.Semaphore(1)

    async def create(self, data, prompt):
        await asyncio.to_thread(validate_upload, data)
        prompt = validate_prompt(prompt)
        client = self.client_factory()  # Refuse unconfigured deployment before creating a job.
        if sum(j["status"] in {"queued", "processing"} for j in self.jobs.values()) >= 4:
            raise GPUError("Generation queue full; try again after a job finishes.")
        identifier = uuid4().hex
        directory = self.root / identifier
        directory.mkdir(parents=True, exist_ok=False)
        image = directory / "input.png"
        image.write_bytes(data)  # Preserve alpha, photographic colors and exact original bytes.
        record = {"job_id": identifier, "status": "queued", "stage": "preprocessing", "model_url": None,
                  "obj_url": None, "error": None, "input_sha256": hashlib.sha256(data).hexdigest(),
                  "prompt_applied": False, "visual_review": "pending"}
        self.jobs[identifier] = record
        task = asyncio.create_task(self.run(record, image, prompt, client))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return {"job_id": identifier, "status": "queued"}

    async def run(self, record, image, prompt, client):
        try:
            async with asyncio.timeout(self.timeout):
                async with self.lock:
                    record.update(status="processing")
                    remote = await client.submit(image, prompt)
                    while True:
                        state = await client.get_status(remote)
                        if state["status"] == "failed":
                            raise GPUError("GPU reconstruction failed. Inspect authenticated GPU worker logs; no model was substituted.")
                        record["stage"] = state["stage"]
                        if state["status"] == "completed":
                            if state.get("input_sha256") != record["input_sha256"]:
                                raise GPUError("GPU input hash mismatch; result rejected.")
                            outputs = {}
                            for extension in ("glb", "obj"):
                                digest = state.get("artifacts", {}).get(extension)
                                if extension == "obj" and digest is None:
                                    continue
                                data = await client.get_result(remote, extension)
                                if not isinstance(digest, str) or not secrets.compare_digest(hashlib.sha256(data).hexdigest(), digest):
                                    raise GPUError("GPU output hash mismatch; result rejected.")
                                report = await asyncio.to_thread(validate_mesh_bytes, data, extension, False)
                                outputs[extension] = (data, report)
                            for extension, (data, _) in outputs.items():
                                (image.parent / ("model." + extension)).write_bytes(data)
                            record.update(status="completed", stage="export", mesh_report=outputs["glb"][1].to_dict(),
                                model_url=f"/api/generate/{record['job_id']}/files/model.glb",
                                obj_url=f"/api/generate/{record['job_id']}/files/model.obj" if "obj" in outputs else None)
                            return
                        await asyncio.sleep(self.poll_seconds)
        except asyncio.CancelledError:
            record.update(status="failed", error="Server stopped before generation completed.")
            raise
        except GPUError as exc:
            record.update(status="failed", error=str(exc))
        except TimeoutError:
            record.update(status="failed", error="GPU job timed out. Check worker before retrying; remote work may still be running.")
        except Exception:
            record.update(status="failed", error="Generation or mesh validation failed. No valid result is available.")

    async def shutdown(self):
        tasks = list(self.tasks)
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task


manager = GenerationManager()


def get_manager():
    return manager
