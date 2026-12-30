"""Copy the files the browser reads for tokenize, layout, EOS, and chat template."""

import shutil
from pathlib import Path
from typing import Final

BROWSER_FILES: Final[tuple[str, ...]] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "generation_config.json",
)
CHAT_TEMPLATE_FILE: Final[str] = "chat_template.jinja"


def copy_browser_files(src: Path, dst: Path) -> None:
    """Copy required browser files, plus `chat_template.jinja` when the repo has it."""
    dst.mkdir(parents=True, exist_ok=True)
    for name in BROWSER_FILES:
        shutil.copy2(src / name, dst / name)
    jinja = src / CHAT_TEMPLATE_FILE
    if jinja.is_file():
        shutil.copy2(jinja, dst / CHAT_TEMPLATE_FILE)
