"""Provider-neutral contracts. No network adapter or example-output fallback exists."""
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from .errors import ProviderUnavailable


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class Capabilities:
    formats: frozenset[str] = frozenset({"glb"})
    textures: bool = True
    appearance_prompt: bool = False


@dataclass(frozen=True)
class ReconstructionRequest:
    image_png: bytes = field(repr=False)
    model: str
    appearance_prompt: str = ""
    seed: int = 0
    require_texture: bool = True


@dataclass(frozen=True)
class ProviderJob:
    id: str
    provider: str
    model: str


@dataclass(frozen=True)
class RemoteArtifact:
    location: str = field(repr=False)
    format: str = "glb"


@dataclass(frozen=True)
class JobStatus:
    state: JobState
    artifact: RemoteArtifact | None = None
    progress: float | None = None
    retry_after_seconds: float | None = None


class ReconstructionProvider(Protocol):
    """Adapters own auth, upload, status mapping and bounded artifact downloads.

    Never automatically retry submit: a timed-out POST may already have created
    a billable task. Poll/read retries must respect provider rate-limit headers.
    Never log signed artifact URLs, image data, keys, or raw provider responses.
    """
    name: str
    capabilities: Capabilities

    async def submit(self, request: ReconstructionRequest) -> ProviderJob: ...
    async def poll(self, job: ProviderJob) -> JobStatus: ...
    async def download(self, artifact: RemoteArtifact, max_bytes: int) -> bytes: ...


class ImageRefiner(Protocol):
    """Separate optional stage; never replace a sketch with text-only generation."""
    async def refine(self, image_png: bytes, prompt: str) -> bytes: ...


class ProviderRegistry:
    def __init__(self) -> None:
        self._providers: dict[str, ReconstructionProvider] = {}

    def register(self, provider: ReconstructionProvider) -> None:
        if provider.name in self._providers:
            raise ValueError("Provider already registered.")
        self._providers[provider.name] = provider

    def get(self, name: str) -> ReconstructionProvider:
        if name not in self._providers:
            raise ProviderUnavailable(
                f"Provider '{name}' has no installed adapter. Remote reconstruction is not implemented or verified yet."
            )
        return self._providers[name]
