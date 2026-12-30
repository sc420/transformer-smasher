"""Stage the patched ONNX files and upload them to a Hugging Face model repo."""

import shutil
from pathlib import Path
from typing import Final

from huggingface_hub import HfApi, get_token

from transformer_smasher.internal.constants import MODEL_ID
from transformer_smasher.internal.paths import (
    BASE_DIR,
    PATCHED_ONNX_DIR,
    PATCHED_TOKENIZER_DIR,
)

LICENSE_NAME: Final[str] = "LICENSE.txt"
NOTICE_NAME: Final[str] = "NOTICE"
NOTICE_TEXT: Final[str] = (
    "Llama 3.2 is licensed under the Llama 3.2 Community License, "
    "Copyright © Meta Platforms, Inc. All Rights Reserved.\n"
)
ONNX_DIR_NAME: Final[str] = "onnxruntime-genai"


def llama32_license_text() -> str:
    """Return the Llama 3.2 Community License text bundled with this package."""
    path = Path(__file__).with_name("llama32_license.txt")
    return path.read_text(encoding="utf-8")


def model_card() -> str:
    """Return a short Hub model card for the patched browser ONNX."""
    return f"""---
license: llama3.2
base_model: meta-llama/Llama-3.2-1B-Instruct
base_model_relation: quantized
library_name: onnxruntime
pipeline_tag: text-generation
tags:
  - onnx
  - llama
  - llama-3.2
  - webgpu
---

# Llama 3.2 1B smasher ONNX

Built with Llama.

4-bit WebGPU ONNX export of Llama 3.2 1B Instruct, with packed smash inputs
for per-layer scales, RMSNorm skips, and residual disconnects. Weights come from [`{MODEL_ID}`](https://huggingface.co/{MODEL_ID}).

## Files

| Path                                | Role                                             |
| :---------------------------------- | :----------------------------------------------- |
| `onnxruntime-genai/model.onnx`      | Graph with packed smash inputs                   |
| `onnxruntime-genai/model.onnx.data` | External weights. Graph asks for this exact name |
| `tokenizer.json`                    | Browser tokenizer                                |
| `tokenizer_config.json`             | Tokenizer config                                 |
| `config.json`                       | Base Llama config                                |
| `LICENSE.txt`                       | Llama 3.2 Community License                      |
| `NOTICE`                            | Required Llama attribution                       |

Keep `model.onnx` and `model.onnx.data` together. Do not rename `.data` to
`.onnx_data`.
"""


def require_repo_id(repo_id: str) -> str:
    """Return a Hub repo id, or raise if it is not `owner/name`."""
    cleaned = repo_id.strip()
    owner, separator, name = cleaned.partition("/")
    if separator != "/" or not owner or not name or "/" in name:
        raise ValueError(f"Repo id must look like owner/name, got {repo_id!r}.")
    return cleaned


def require_patched_files(
    onnx_dir: Path = PATCHED_ONNX_DIR,
    tokenizer_dir: Path = PATCHED_TOKENIZER_DIR,
    base_dir: Path = BASE_DIR,
) -> None:
    """Raise if export-onnx has not written the files the Hub upload needs."""
    missing: list[str] = []
    checks = (
        (onnx_dir, "model.onnx"),
        (onnx_dir, "model.onnx.data"),
        (tokenizer_dir, "tokenizer.json"),
        (tokenizer_dir, "tokenizer_config.json"),
        (base_dir, "config.json"),
    )
    for folder, name in checks:
        path = folder / name
        if not path.is_file():
            missing.append(str(path))
    if missing:
        joined = "\n".join(missing)
        raise FileNotFoundError(
            "Patched model files are missing. Run uv run export-onnx first.\n" + joined
        )


def stage_hub_folder(
    dest: Path,
    onnx_dir: Path = PATCHED_ONNX_DIR,
    tokenizer_dir: Path = PATCHED_TOKENIZER_DIR,
    base_dir: Path = BASE_DIR,
) -> Path:
    """Copy the patched model into the Hub layout under dest."""
    require_patched_files(onnx_dir, tokenizer_dir, base_dir)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    onnx_dest = dest / ONNX_DIR_NAME
    onnx_dest.mkdir()
    shutil.copy2(onnx_dir / "model.onnx", onnx_dest / "model.onnx")
    shutil.copy2(onnx_dir / "model.onnx.data", onnx_dest / "model.onnx.data")
    shutil.copy2(tokenizer_dir / "tokenizer.json", dest / "tokenizer.json")
    shutil.copy2(
        tokenizer_dir / "tokenizer_config.json", dest / "tokenizer_config.json"
    )
    shutil.copy2(base_dir / "config.json", dest / "config.json")
    (dest / "README.md").write_text(model_card(), encoding="utf-8")
    (dest / LICENSE_NAME).write_text(llama32_license_text(), encoding="utf-8")
    (dest / NOTICE_NAME).write_text(NOTICE_TEXT, encoding="utf-8")
    return dest


def require_hub_login() -> None:
    """Raise if this machine has no Hugging Face token."""
    if get_token() is None:
        raise RuntimeError(
            "No Hugging Face token found. Run `uv run hf auth login` and paste a "
            "fine-grained token with write access to the model repo."
        )


def upload_hub_folder(folder: Path, repo_id: str) -> str:
    """Upload a staged folder to an existing public model repo."""
    api = HfApi()
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload patched Llama 3.2 ONNX for transformer-smasher",
    )
    return f"https://huggingface.co/{repo_id}"
