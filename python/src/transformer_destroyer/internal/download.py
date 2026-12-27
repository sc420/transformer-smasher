"""Download the model."""

from pathlib import Path

from huggingface_hub import snapshot_download

from transformer_destroyer.internal.constants import MODEL_ID
from transformer_destroyer.internal.paths import BASE_DIR


def ensure_model(local_dir: Path = BASE_DIR) -> Path:
    """Download the public weight copy if it is not already on disk."""
    weights = local_dir / "model.safetensors"
    tokenizer = local_dir / "tokenizer.json"
    if weights.exists() and tokenizer.exists():
        return local_dir
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(local_dir),
        ignore_patterns=["*.gguf", "*.md", "*.png"],
    )
    return local_dir
