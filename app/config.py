from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path


def resolve_model_name() -> str:
    configured = os.environ.get("QWEN_ASR_MODEL")
    if configured:
        return configured

    local_model_dir = Path.cwd() / "Qwen3-ASR-0.6B"
    if local_model_dir.exists():
        return str(local_model_dir)

    return "Qwen/Qwen3-ASR-0.6B"


def resolve_debug_enabled() -> bool:
    configured = os.environ.get("QWEN_ASR_DEBUG", "")
    return configured.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class RuntimeConfig:
    device: str
    dtype: object


@dataclass(frozen=True)
class AppSettings:
    data_root: Path = Path("data")
    model_name: str | None = None
    debug: bool | None = None
    queue_max: int = 10
    host: str = "0.0.0.0"
    port: int = 8000
    sample_rate: int = 16_000
    target_chunk_seconds: float = 120.0
    max_chunk_seconds: float = 150.0
    min_silence_duration: float = 0.6
    silence_noise_level: str = "-30dB"
    max_new_tokens: int = 4096
    worker_poll_seconds: float = 0.25
    uploads_dir: Path = field(init=False)
    work_dir: Path = field(init=False)
    results_dir: Path = field(init=False)
    static_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        data_root = Path(self.data_root)
        object.__setattr__(self, "data_root", data_root)
        if self.model_name is None:
            object.__setattr__(self, "model_name", resolve_model_name())
        if self.debug is None:
            object.__setattr__(self, "debug", resolve_debug_enabled())
        object.__setattr__(self, "uploads_dir", data_root / "uploads")
        object.__setattr__(self, "work_dir", data_root / "work")
        object.__setattr__(self, "results_dir", data_root / "results")
        object.__setattr__(
            self,
            "static_dir",
            Path(__file__).resolve().parent / "static",
        )


def detect_runtime(torch_module=None) -> RuntimeConfig:
    if torch_module is None:
        try:
            import torch as torch_module  # type: ignore[no-redef]
        except ModuleNotFoundError:
            return RuntimeConfig(device="cpu", dtype="float32")

    if torch_module.cuda.is_available():
        return RuntimeConfig(device="cuda", dtype=torch_module.bfloat16)

    has_mps = hasattr(torch_module, "backends") and hasattr(torch_module.backends, "mps")
    if has_mps and torch_module.backends.mps.is_available():
        return RuntimeConfig(device="mps", dtype=torch_module.float16)

    return RuntimeConfig(device="cpu", dtype=torch_module.float32)
