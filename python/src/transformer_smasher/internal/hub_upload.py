"""Stage the patched ONNX files and upload them to a Hugging Face model repo."""

import shutil
from pathlib import Path
from typing import Final

from huggingface_hub import HfApi, get_token

from transformer_smasher.internal.browser_files import BROWSER_FILES, copy_browser_files
from transformer_smasher.internal.models import ModelSpec
from transformer_smasher.internal.paths import (
    base_dir,
    patched_onnx_dir,
    patched_tokenizer_dir,
)

LICENSE_NAME: Final[str] = "LICENSE.txt"
NOTICE_NAME: Final[str] = "NOTICE"
NOTICE_TEXT: Final[str] = (
    "Llama 3.2 is licensed under the Llama 3.2 Community License, "
    "Copyright © Meta Platforms, Inc. All Rights Reserved.\n"
)
ONNX_DIR_NAME: Final[str] = "onnxruntime-genai"
QWEN_LICENSE_NAME: Final[str] = "qwen-research"
QWEN_LICENSE_LINK: Final[str] = (
    "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE"
)


def llama32_license_text() -> str:
    """Return the Llama 3.2 Community License text bundled with this package."""
    path = Path(__file__).with_name("llama32_license.txt")
    return path.read_text(encoding="utf-8")


def apache_license_text() -> str:
    """Return the Apache 2.0 license text bundled with this package."""
    path = Path(__file__).with_name("apache_license.txt")
    return path.read_text(encoding="utf-8")


def model_card(model: ModelSpec) -> str:
    """Return a short Hub model card for the patched browser ONNX."""
    tags = "\n".join(f"  - {tag}" for tag in model.tags)
    license_block = _card_license(model)
    notice = "Built with Llama.\n\n" if model.license == "llama3.2" else ""
    license_file = (
        "| `LICENSE.txt`                       | Llama 3.2 Community License                      |\n"
        "| `NOTICE`                            | Required Llama attribution                       |\n"
        if model.license == "llama3.2"
        else "| `LICENSE`                           | Base model license                               |\n"
    )
    return f"""---
{license_block}base_model: {model.base_model}
base_model_relation: quantized
library_name: onnxruntime
pipeline_tag: text-generation
tags:
{tags}
---

# {model.display_name} smasher ONNX

{notice}4-bit WebGPU ONNX export of {model.display_name}, with smash inputs
for embedding scale, per-layer scales, RMSNorm skips, residual disconnects, and final RMSNorm. Weights come from [`{model.weights}`](https://huggingface.co/{model.weights}).

## Files

| Path                                | Role                                             |
| :---------------------------------- | :----------------------------------------------- |
| `onnxruntime-genai/model.onnx`      | Graph with packed smash inputs                   |
| `onnxruntime-genai/model.onnx.data` | External weights. Graph asks for this exact name |
| `tokenizer.json`                    | Browser tokenizer                                |
| `tokenizer_config.json`             | Tokenizer config and chat template               |
| `config.json`                       | Layout                                           |
| `generation_config.json`            | EOS ids                                          |
| `chat_template.jinja`               | Chat template, when the repo has that file       |
{license_file}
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
    onnx_dir: Path,
    tokenizer_dir: Path,
) -> None:
    """Raise if export-onnx has not written the files the Hub upload needs."""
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
            "Patched model files are missing. Run uv run export-onnx first.\n" + joined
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
    require_patched_files(onnx_dir, tokenizer_dir)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    onnx_dest = dest / ONNX_DIR_NAME
    onnx_dest.mkdir()
    shutil.copy2(onnx_dir / "model.onnx", onnx_dest / "model.onnx")
    shutil.copy2(onnx_dir / "model.onnx.data", onnx_dest / "model.onnx.data")
    copy_browser_files(tokenizer_dir, dest)
    (dest / "README.md").write_text(model_card(model), encoding="utf-8")
    _write_license_files(dest, model, weights_dir)
    return dest


def require_hub_login() -> None:
    """Raise if this machine has no Hugging Face token."""
    if get_token() is None:
        raise RuntimeError(
            "No Hugging Face token found. Run `uv run hf auth login` and paste a "
            "fine-grained token with write access to the model repo."
        )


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


def _card_license(model: ModelSpec) -> str:
    if model.license == "qwen-research":
        return (
            "license: other\n"
            f"license_name: {QWEN_LICENSE_NAME}\n"
            f"license_link: {QWEN_LICENSE_LINK}\n"
        )
    return f"license: {model.license}\n"


def _write_license_files(dest: Path, model: ModelSpec, weights_dir: Path) -> None:
    if model.license == "llama3.2":
        (dest / LICENSE_NAME).write_text(llama32_license_text(), encoding="utf-8")
        (dest / NOTICE_NAME).write_text(NOTICE_TEXT, encoding="utf-8")
        return
    source = _license_source(weights_dir)
    if source is not None:
        shutil.copy2(source, dest / "LICENSE")
        return
    if model.license == "apache-2.0":
        (dest / "LICENSE").write_text(apache_license_text(), encoding="utf-8")
        return
    raise FileNotFoundError(
        f"Base model license is missing in {weights_dir}. "
        "Download the weights again so LICENSE is present."
    )


def _license_source(weights_dir: Path) -> Path | None:
    for name in ("LICENSE", "LICENSE.txt"):
        path = weights_dir / name
        if path.is_file():
            return path
    return None
