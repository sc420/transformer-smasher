"""Repo folders for the downloaded weights and the patched ONNX."""

from pathlib import Path
from typing import Final

from transformer_smasher.internal.models import ModelSpec

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[4]
PATCHED_ROOT: Final[Path] = REPO_ROOT / "models" / "patched"
WEB_MODELS_DIR: Final[Path] = REPO_ROOT / "web" / "public" / "models"


def base_dir(model: ModelSpec) -> Path:
    """Return the Hugging Face snapshot folder for one model."""
    return REPO_ROOT / "models" / "base" / model.folder


def patched_dir(model: ModelSpec) -> Path:
    """Return the patched export folder for one model."""
    return PATCHED_ROOT / model.folder


def patched_onnx_dir(model: ModelSpec) -> Path:
    """Return the patched ONNX folder for one model."""
    return patched_dir(model) / "onnxruntime-genai"


def patched_tokenizer_dir(model: ModelSpec) -> Path:
    """Return the browser tokenizer folder for one model."""
    return patched_dir(model) / "huggingface"


def web_model_dir(model: ModelSpec) -> Path:
    """Return the Vite public folder for one model."""
    return WEB_MODELS_DIR / model.folder
