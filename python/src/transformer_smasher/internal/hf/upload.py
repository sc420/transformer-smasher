"""Stage the patched ONNX files and upload them to a Hugging Face model repo."""

import shutil
from pathlib import Path
from typing import Final

from huggingface_hub import HfApi, get_token

from transformer_smasher.internal.browser_files import BROWSER_FILES, copy_browser_files
from transformer_smasher.internal.hf.license.write import write_license_files
from transformer_smasher.internal.hf.model_card import model_card
from transformer_smasher.internal.models import ModelSpec
from transformer_smasher.internal.paths import (
    base_dir,
    patched_onnx_dir,
    patched_tokenizer_dir,
)

ONNX_DIR_NAME: Final[str] = "onnxruntime-genai"


def get_repo_id(repo_id: str) -> str:
    """Return a Hub repo id, or raise if it is not `owner/name`."""
    cleaned = repo_id.strip()
    owner, separator, name = cleaned.partition("/")
    if separator != "/" or not owner or not name or "/" in name:
        raise ValueError(f"Repo id must look like owner/name, got {repo_id!r}.")
    return cleaned


def require_hub_login() -> None:
    """Raise if this machine has no Hugging Face token."""
    if get_token() is None:
        raise RuntimeError(
            "No Hugging Face token found. Run `uv run hf auth login` and paste a "
            "fine-grained token with write access to the model repo."
        )


def check_patched_files(
    onnx_dir: Path,
    tokenizer_dir: Path,
) -> None:
    """Raise if patch has not written the files the Hub upload needs."""
    missing: list[str] = []
    checks = (
        (onnx_dir, "model.onnx"),
        (onnx_dir, "model.onnx.data"),
        *((tokenizer_dir, name) for name in BROWSER_FILES),
    )
    for folder, name in checks:
        path = folder / name
        if not path.is_file():
            missing.append(str(path))
    if missing:
        joined = "\n".join(missing)
        raise FileNotFoundError(
            "Patched model files are missing. Run uv run patch first.\n" + joined
        )


def stage_hub_folder(
    dest: Path,
    model: ModelSpec,
    onnx_dir: Path | None = None,
    tokenizer_dir: Path | None = None,
    weights_dir: Path | None = None,
) -> Path:
    """Copy the patched model into the Hub layout under dest."""
    onnx_dir = patched_onnx_dir(model) if onnx_dir is None else onnx_dir
    tokenizer_dir = (
        patched_tokenizer_dir(model) if tokenizer_dir is None else tokenizer_dir
    )
    weights_dir = base_dir(model) if weights_dir is None else weights_dir
    check_patched_files(onnx_dir, tokenizer_dir)

    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    onnx_dest = dest / ONNX_DIR_NAME
    onnx_dest.mkdir()
    shutil.copy2(onnx_dir / "model.onnx", onnx_dest / "model.onnx")
    shutil.copy2(onnx_dir / "model.onnx.data", onnx_dest / "model.onnx.data")
    copy_browser_files(tokenizer_dir, dest)

    (dest / "README.md").write_text(model_card(model), encoding="utf-8")
    write_license_files(dest, model, weights_dir)
    return dest


def upload_hub_folder(folder: Path, repo_id: str, model: ModelSpec) -> str:
    """Create the public model repo if needed, then upload a staged folder."""
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload patched {model.display_name} ONNX for transformer-smasher",
    )
    return f"https://huggingface.co/{repo_id}"
