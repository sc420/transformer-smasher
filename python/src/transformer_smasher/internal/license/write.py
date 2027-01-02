"""Write Hub license files and the model-card license YAML."""

import shutil
from pathlib import Path
from typing import Final

from transformer_smasher.internal.models import ModelSpec

LICENSE_NAME: Final[str] = "LICENSE.txt"
NOTICE_NAME: Final[str] = "NOTICE"
NOTICE_TEXT: Final[str] = (
    "Llama 3.2 is licensed under the Llama 3.2 Community License, "
    "Copyright © Meta Platforms, Inc. All Rights Reserved.\n"
)
QWEN_LICENSE_NAME: Final[str] = "qwen-research"
QWEN_LICENSE_LINK: Final[str] = (
    "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE"
)


def write_license_files(dest: Path, model: ModelSpec, weights_dir: Path) -> None:
    """Write LICENSE and NOTICE files into a staged Hub folder."""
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


def card_license(model: ModelSpec) -> str:
    """Return the Hub model-card YAML license block for one model."""
    if model.license == "qwen-research":
        return (
            "license: other\n"
            f"license_name: {QWEN_LICENSE_NAME}\n"
            f"license_link: {QWEN_LICENSE_LINK}\n"
        )
    return f"license: {model.license}\n"


def llama32_license_text() -> str:
    """Return the Llama 3.2 Community License text bundled with this package."""
    path = Path(__file__).with_name("llama32_license.txt")
    return path.read_text(encoding="utf-8")


def apache_license_text() -> str:
    """Return the Apache 2.0 license text bundled with this package."""
    path = Path(__file__).with_name("apache_license.txt")
    return path.read_text(encoding="utf-8")


def _license_source(weights_dir: Path) -> Path | None:
    for name in ("LICENSE", "LICENSE.txt"):
        path = weights_dir / name
        if path.is_file():
            return path
    return None
