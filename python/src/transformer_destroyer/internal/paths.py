"""Repo folders for the downloaded weights and the patched ONNX."""

from pathlib import Path
from typing import Final

from transformer_destroyer.internal.constants import MODEL_DIR_NAME

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[4]
BASE_DIR: Final[Path] = REPO_ROOT / "models" / "base" / MODEL_DIR_NAME
PATCHED_ROOT: Final[Path] = REPO_ROOT / "models" / "patched"
PATCHED_DIR: Final[Path] = PATCHED_ROOT / MODEL_DIR_NAME
PATCHED_ONNX_DIR: Final[Path] = PATCHED_DIR / "onnxruntime-genai"
PATCHED_TOKENIZER_DIR: Final[Path] = PATCHED_DIR / "huggingface"
WEB_MODELS_DIR: Final[Path] = REPO_ROOT / "web" / "public" / "models"
