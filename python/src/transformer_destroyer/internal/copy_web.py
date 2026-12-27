"""Copy the patched browser model into web/public."""

import shutil
from pathlib import Path


def copy_to_web(src: Path, dst: Path) -> Path:
    """Replace dst with a copy of src so Vite can serve the patched model."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)
    return dst
