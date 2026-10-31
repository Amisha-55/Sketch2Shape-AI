"""Provider-neutral orchestration. No automatic provider fallback or resubmission."""
import asyncio
from dataclasses import dataclass
import math
import time

from .config import Settings
from .errors import InputError, ProviderFailure, ProviderTimeout, ProviderUnavailable
from .mesh_validation import MAX_MESH_BYTES, MeshReport, validate_mesh_bytes
from .preprocessing import PreparedSketch, prepare_sketch, validate_prompt
from .providers import (
    ImageRefiner, JobState, ProviderJob, ReconstructionProvider, ReconstructionRequest,
)


@dataclass(frozen=True)
class ReconstructionResult:
    job: ProviderJob
    prepared: PreparedSketch
    mesh: bytes
    report: MeshReport
    elapsed_seconds: float


async def wait_for_mesh(
    provider: ReconstructionProvider, job: ProviderJob, *,
    timeout_seconds: float = 3600, poll_interval_seconds: float = 5,
    require_texture: bool = True,
) -> tuple[bytes, MeshReport]:
    """Resume an existing task without creating a new billable job."""
    if job.provider != provider.name:
        raise InputError("Job belongs to a different provider.")
    for value in (timeout_seconds, poll_interval_seconds):
        if not math.isfinite(value) or value <= 0:
            raise InputError("Wait settings must be finite and positive.")
    try:
        async with asyncio.timeout(timeout_seconds):
            while True:
                status = await provider.poll(job)
                if status.state in {JobState.FAILED, JobState.CANCELLED}:
                    raise ProviderFailure(f"Provider task {job.id} ended with {status.state}.")
                if status.state == JobState.SUCCEEDED:
                    if status.artifact is None:
                        raise ProviderFailure("Provider reported success without an artifact.")
                    if status.artifact.format not in provider.capabilities.formats:
                        raise ProviderFailure("Provider returned an unsupported artifact format.")
                    data = await provider.download(status.artifact, MAX_MESH_BYTES)
                    report = await asyncio.to_thread(
                        validate_mesh_bytes, data, status.artifact.format, require_texture
                    )
                    return data, report
                delay = status.retry_after_seconds
                if delay is not None and (not math.isfinite(delay) or delay < 0):
                    raise ProviderFailure("Provider returned an invalid retry interval.")
                await asyncio.sleep(max(poll_interval_seconds, delay or 0))
    except TimeoutError as exc:
        raise ProviderTimeout(job.id) from exc


async def reconstruct(
    data: bytes, prompt: str | None, provider: ReconstructionProvider,
    settings: Settings, *, refiner: ImageRefiner | None = None, seed: int = 0,
) -> ReconstructionResult:
    if not settings.allow_remote_generation:
        raise ProviderUnavailable("Remote generation is disabled. No request was submitted.")
    if settings.provider != provider.name or not settings.model:
        raise InputError("Select the matching provider and an explicit model version.")
    if not provider.capabilities.textures:
        raise ProviderUnavailable("Provider cannot deliver required textures.")
    prompt = validate_prompt(prompt)
    if prompt and not provider.capabilities.appearance_prompt and refiner is None:
        raise InputError("This provider needs a sketch-conditioned refiner to apply an appearance prompt.")
    started = time.perf_counter()
    prepared = await asyncio.to_thread(prepare_sketch, data)
    image = prepared.png
    if refiner is not None:
        image = await refiner.refine(image, prompt)
        # Decode/validate refinement before upload without claiming fidelity.
        from .preprocessing import decode_image
        decode_image(image)
    request = ReconstructionRequest(
        image_png=image, model=settings.model, appearance_prompt=prompt if refiner is None else "",
        seed=seed, require_texture=True,
    )
    # Submit exactly once. An adapter must bound network calls and preserve job
    # IDs; an ambiguous POST timeout must be reconciled rather than retried.
    job = await provider.submit(request)
    if job.model != settings.model:
        raise ProviderFailure("Provider job model differs from the requested version.")
    mesh, report = await wait_for_mesh(
        provider, job, timeout_seconds=settings.timeout_seconds,
        poll_interval_seconds=settings.poll_interval_seconds,
    )
    return ReconstructionResult(job, prepared, mesh, report, time.perf_counter() - started)
