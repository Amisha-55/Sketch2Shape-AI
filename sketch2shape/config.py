from dataclasses import dataclass, field
import math
import os
from collections.abc import Mapping

from .errors import InputError


@dataclass(frozen=True)
class Settings:
    provider: str = "disabled"
    model: str = ""
    allow_remote_generation: bool = False
    timeout_seconds: float = 3600
    poll_interval_seconds: float = 5
    api_keys: Mapping[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.provider not in {"disabled", "meshy", "tripo", "fal", "replicate", "huggingface"}:
            raise InputError("Unknown reconstruction provider.")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise InputError("Generation timeout must be finite and positive.")
        if not math.isfinite(self.poll_interval_seconds) or self.poll_interval_seconds <= 0:
            raise InputError("Poll interval must be finite and positive.")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        source = os.environ if env is None else env
        flag = source.get("ALLOW_REMOTE_GENERATION", "false").lower().strip()
        if flag not in {"true", "false"}:
            raise InputError("ALLOW_REMOTE_GENERATION must be true or false.")
        try:
            timeout = float(source.get("GENERATION_TIMEOUT_SECONDS", "3600"))
            poll = float(source.get("POLL_INTERVAL_SECONDS", "5"))
        except ValueError as exc:
            raise InputError("Timeout and poll interval must be numeric.") from exc
        return cls(
            provider=source.get("RECONSTRUCTION_PROVIDER", "disabled").strip().lower(),
            model=source.get("RECONSTRUCTION_MODEL", "").strip(),
            allow_remote_generation=flag == "true",
            timeout_seconds=timeout,
            poll_interval_seconds=poll,
            api_keys={name: source.get(key, "") for name, key in {
                "meshy": "MESHY_API_KEY", "tripo": "TRIPO_API_KEY", "fal": "FAL_KEY",
                "replicate": "REPLICATE_API_TOKEN", "huggingface": "HF_TOKEN",
            }.items()},
        )
