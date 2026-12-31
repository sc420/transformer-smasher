"""Built-in models for download, export, smash, and Hub upload."""

from dataclasses import dataclass
from typing import Final, Literal

LicenseKind = Literal["llama3.2", "apache-2.0", "qwen-research"]


@dataclass(frozen=True)
class ModelSpec:
    """One built-in Instruct model and the Hub files that go with it."""

    id: str
    folder: str
    display_name: str
    weights: str
    base_model: str
    license: LicenseKind
    hub_repo: str
    tags: tuple[str, ...]


SMOLLM2_360M: Final[ModelSpec] = ModelSpec(
    id="smollm2-360m",
    folder="SmolLM2-360M-Instruct",
    display_name="SmolLM2 360M Instruct",
    weights="HuggingFaceTB/SmolLM2-360M-Instruct",
    base_model="HuggingFaceTB/SmolLM2-360M-Instruct",
    license="apache-2.0",
    hub_repo="sc420/SmolLM2-360M-smasher-onnx",
    tags=("onnx", "smollm2", "webgpu"),
)
LLAMA_1B: Final[ModelSpec] = ModelSpec(
    id="llama-1b",
    folder="Llama-3.2-1B-Instruct",
    display_name="Llama 3.2 1B Instruct",
    weights="unsloth/Llama-3.2-1B-Instruct",
    base_model="meta-llama/Llama-3.2-1B-Instruct",
    license="llama3.2",
    hub_repo="sc420/Llama-3.2-1B-smasher-onnx",
    tags=("onnx", "llama", "llama-3.2", "webgpu"),
)
QWEN_15B: Final[ModelSpec] = ModelSpec(
    id="qwen2.5-1.5b",
    folder="Qwen2.5-1.5B-Instruct",
    display_name="Qwen2.5 1.5B Instruct",
    weights="Qwen/Qwen2.5-1.5B-Instruct",
    base_model="Qwen/Qwen2.5-1.5B-Instruct",
    license="apache-2.0",
    hub_repo="sc420/Qwen2.5-1.5B-smasher-onnx",
    tags=("onnx", "qwen2.5", "webgpu"),
)
QWEN_3B: Final[ModelSpec] = ModelSpec(
    id="qwen2.5-3b",
    folder="Qwen2.5-3B-Instruct",
    display_name="Qwen2.5 3B Instruct",
    weights="Qwen/Qwen2.5-3B-Instruct",
    base_model="Qwen/Qwen2.5-3B-Instruct",
    license="qwen-research",
    hub_repo="sc420/Qwen2.5-3B-smasher-onnx",
    tags=("onnx", "qwen2.5", "webgpu"),
)
MODELS: Final[tuple[ModelSpec, ...]] = (
    SMOLLM2_360M,
    LLAMA_1B,
    QWEN_15B,
    QWEN_3B,
)
DEFAULT_MODEL: Final[ModelSpec] = LLAMA_1B


def require_model(name: str) -> ModelSpec:
    """Return the built-in model for an id or folder name."""
    cleaned = name.strip()
    for model in MODELS:
        if cleaned in {model.id, model.folder}:
            return model
    known = ", ".join(model.id for model in MODELS)
    raise ValueError(f"Unknown model {name!r}. Use one of: {known}.")


def model_ids() -> str:
    """Return the built-in model ids as a comma-separated list."""
    return ", ".join(model.id for model in MODELS)
