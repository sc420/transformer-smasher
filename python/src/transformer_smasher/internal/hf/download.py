"""Download model weights from Hugging Face."""

from pathlib import Path
from typing import Final

from huggingface_hub import snapshot_download

ALLOW_PATTERNS: Final[tuple[str, ...]] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "*.safetensors",
    "model.safetensors.index.json",
    "LICENSE",
    "LICENSE.txt",
)


def ensure_downloaded_model(repo_id: str, local_dir: Path) -> Path:
    """Download the public weight copy if it is not already on disk."""
    if _snapshot_ready(local_dir):
        return local_dir
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        allow_patterns=list(ALLOW_PATTERNS),
    )
    return local_dir


def _snapshot_ready(local_dir: Path) -> bool:
    tokenizer = local_dir / "tokenizer.json"
    config = local_dir / "config.json"
    weights = any(local_dir.glob("*.safetensors"))
    return tokenizer.is_file() and config.is_file() and weights
