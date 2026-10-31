"""Anonymous-only public Space adapter. No tokens, paid APIs, or local inference."""
import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import tempfile
import threading
from typing import Any, Callable
from urllib.parse import quote, urlparse
from uuid import uuid4

import httpx

from .errors import InputError, ProviderFailure, ProviderUnavailable
from .preprocessing import decode_image
from .providers import Capabilities, JobState, JobStatus, ProviderJob, ReconstructionRequest, RemoteArtifact

BACKENDS = {
    "trellis2": {
        "space": "microsoft/TRELLIS.2",
        "host": "https://microsoft-trellis-2.hf.space",
        "model": "microsoft/TRELLIS.2-4B",
        "revision": "ebf60b20fc5a4607f90a1c11c0aab0ceeda5429d",
        "endpoints": {"/start_session", "/image_to_3d", "/extract_glb"},
    },
    "hunyuan2": {
        "space": "tencent/Hunyuan3D-2",
        "host": "https://tencent-hunyuan3d-2.hf.space",
        "model": "tencent/Hunyuan3D-2",
        "revision": "40b9abf02675534b9e80e3150bd97b85c135c8c8",
        "endpoints": {"/generation_all"},
    },
}


def anonymous_client(host: str):
    import os
    from gradio_client import Client
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    # False explicitly disables both environment and cached Hugging Face tokens.
    # Using a bare URL also avoids Hub authentication during Space resolution.
    return Client(
        host, token=False, verbose=False, download_files=False,
        analytics_enabled=False, max_workers=2, httpx_kwargs={"timeout": 60},
        headers={"x-hf-authorization": ""},
    )


def safe_failure(exc: Exception) -> str:
    text = str(exc).lower()
    if "quota" in text or "gpu duration" in text:
        return "Free GPU quota is unavailable or insufficient. Wait for its reset; no paid fallback or automatic retry was used."
    if any(term in text for term in ("sign up", "sign in", "log in", "login", "authentication", "unauthorized", "401", "403")):
        return "Anonymous API access was denied. A free-account access path must be verified before changing authentication."
    if "zerogpu" in text or "gpu" in text:
        return "The free Space could not allocate or execute GPU inference. Check its status and free quota."
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "Free Space wait timed out. Do not automatically submit another generation."
    return f"Free Space request failed ({type(exc).__name__}). No substitute asset was produced."


def artifact_url(value: Any, host: str, prefix: str) -> str:
    if isinstance(value, dict) and value.get("__type__") == "update":
        value = value.get("value")
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    if isinstance(value, dict):
        location = value.get("url") or value.get("path")
    else:
        location = value
    if not isinstance(location, str) or not location:
        raise ProviderFailure("Space returned no downloadable GLB.")
    if not location.startswith("https://"):
        location = host + "/" + prefix.strip("/") + ("/" if prefix.strip("/") else "") + "file=" + quote(location, safe="/")
    parsed = urlparse(location)
    if parsed.scheme != "https" or parsed.netloc != urlparse(host).netloc or parsed.username or parsed.password:
        raise ProviderFailure("Space returned a file outside its approved HTTPS origin.")
    if not parsed.path.lower().endswith(".glb"):
        raise ProviderFailure("Space output is not a GLB file.")
    return location


@dataclass
class _Task:
    future: Future | None = None
    stage: str = "connecting"
    queue_rank: int | None = None
    error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


class HuggingFaceProvider:
    name = "huggingface"
    capabilities = Capabilities(appearance_prompt=False)

    def __init__(self, backend: str = "trellis2", *, client_factory: Callable = anonymous_client):
        if backend not in BACKENDS:
            raise InputError("Only the reviewed trellis2 and hunyuan2 public Spaces are allowed.")
        self.backend = backend
        self.spec = BACKENDS[backend]
        self._client_factory = client_factory
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="free-space")
        self._tasks: dict[str, _Task] = {}
        self._artifacts: set[str] = set()

    @property
    def model(self) -> str:
        return self.spec["model"]

    async def submit(self, request: ReconstructionRequest) -> ProviderJob:
        if request.model != self.model:
            raise InputError("Request model does not match the selected free Space.")
        if request.appearance_prompt:
            raise InputError("This image-only Space cannot apply text prompts; use a verified refiner.")
        if not 0 <= request.seed <= 2**31 - 1:
            raise InputError("Seed must be between zero and 2^31-1.")
        decode_image(request.image_png)
        if any(task.future is not None and not task.future.done() for task in self._tasks.values()):
            raise ProviderUnavailable("One free job is already active; resume it instead of submitting again.")
        task_id = uuid4().hex
        task = _Task()
        self._tasks[task_id] = task
        task.future = self._executor.submit(self._run, task, request)
        return ProviderJob(task_id, self.name, request.model)

    def describe(self, job: ProviderJob) -> dict:
        task = self._tasks.get(job.id)
        if task is None:
            raise ProviderUnavailable("Session job not found. Resume requires the original running process.")
        with task.lock:
            return {"stage": task.stage, "queue_rank": task.queue_rank, "error": task.error}

    def _call(self, client, task: _Task, endpoint: str, **kwargs):
        with task.lock:
            task.stage = endpoint.strip("/")
        job = client.submit(api_name=endpoint, **kwargs)
        # Gradio manages SSE/queue communication. Do not duplicate submissions.
        import time
        deadline = time.monotonic() + 900
        while not job.done():
            status = job.status()
            with task.lock:
                task.queue_rank = getattr(status, "rank", None)
            if time.monotonic() >= deadline:
                raise TimeoutError("Free Space stage wait expired")
            time.sleep(0.5)
        return job.result()

    def _run(self, task: _Task, request: ReconstructionRequest) -> str:
        client = None
        try:
            client = self._client_factory(self.spec["host"])
            info = client.view_api(return_format="dict", print_info=False)
            if not self.spec["endpoints"].issubset(info.get("named_endpoints", {})):
                raise ProviderUnavailable("Public Space API schema changed; review it before submitting.")
            with tempfile.TemporaryDirectory(prefix="sketch2shape-input-") as directory:
                path = Path(directory) / "prepared.png"
                path.write_bytes(request.image_png)
                from gradio_client import handle_file
                if self.backend == "trellis2":
                    self._call(client, task, "/start_session")
                    # Direct CV-prepared sketch. Skip BRIA background removal:
                    # no unreviewed downstream model/service is invoked.
                    self._call(
                        client, task, "/image_to_3d", image=handle_file(str(path)),
                        seed=request.seed, resolution="512",
                        ss_guidance_strength=7.5, ss_guidance_rescale=0.7,
                        ss_sampling_steps=12, ss_rescale_t=5.0,
                        shape_slat_guidance_strength=7.5, shape_slat_guidance_rescale=0.5,
                        shape_slat_sampling_steps=12, shape_slat_rescale_t=3.0,
                        tex_slat_guidance_strength=1.0, tex_slat_guidance_rescale=0.0,
                        tex_slat_sampling_steps=12, tex_slat_rescale_t=3.0,
                    )
                    result = self._call(client, task, "/extract_glb", decimation_target=100000, texture_size=1024)
                    value = result[0]
                else:
                    result = self._call(
                        client, task, "/generation_all", caption=None, image=handle_file(str(path)),
                        mv_image_front=None, mv_image_back=None, mv_image_left=None, mv_image_right=None,
                        steps=30, guidance_scale=5.0, seed=request.seed, octree_resolution=256,
                        check_box_rembg=False, num_chunks=8000, randomize_seed=False,
                    )
                    value = result[1]  # Explicitly use textured output, not shape-only result[0].
                location = artifact_url(value, self.spec["host"], client.api_prefix)
                self._artifacts.add(location)
                with task.lock:
                    task.stage = "ready_to_download"
                return location
        except Exception as exc:
            with task.lock:
                task.error = str(exc) if isinstance(exc, (InputError, ProviderUnavailable, ProviderFailure)) else safe_failure(exc)
                task.stage = "failed"
            raise ProviderFailure(task.error) from None
        finally:
            if client is not None:
                client.close()

    async def poll(self, job: ProviderJob) -> JobStatus:
        if job.provider != self.name or job.model != self.model or job.id not in self._tasks:
            raise ProviderUnavailable("Unknown free-provider session job.")
        task = self._tasks[job.id]
        if not task.future.done():
            return JobStatus(JobState.RUNNING, retry_after_seconds=2)
        try:
            location = task.future.result()
        except ProviderFailure as exc:
            raise ProviderFailure(str(exc)) from None
        return JobStatus(JobState.SUCCEEDED, RemoteArtifact(location, "glb"))

    async def download(self, artifact: RemoteArtifact, max_bytes: int) -> bytes:
        if artifact.location not in self._artifacts:
            raise ProviderFailure("Artifact does not belong to a completed job in this session.")
        artifact_url(artifact.location, self.spec["host"], "")
        data = bytearray()
        try:
            async with httpx.AsyncClient(timeout=60, follow_redirects=False) as client:
                async with client.stream("GET", artifact.location) as response:
                    response.raise_for_status()
                    length = response.headers.get("content-length")
                    if length and int(length) > max_bytes:
                        raise ProviderFailure("Generated model exceeds download size limit.")
                    async for chunk in response.aiter_bytes():
                        data.extend(chunk)
                        if len(data) > max_bytes:
                            raise ProviderFailure("Generated model exceeds download size limit.")
        except (httpx.HTTPError, ValueError):
            raise ProviderFailure("Could not download the generated GLB. Resume download before the Space clears its cache.") from None
        return bytes(data)

    def close(self) -> None:
        # Running remote calls are not claimed to be cancelled. Session state
        # resumes only in this process; a restart needs a new explicit attempt.
        self._executor.shutdown(wait=False, cancel_futures=False)
