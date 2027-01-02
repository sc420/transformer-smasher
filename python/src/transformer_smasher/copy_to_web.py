"""Copy the patched browser models into web/public."""

import argparse
import shutil
from pathlib import Path

from transformer_smasher.internal.models import MODELS, ModelSpec
from transformer_smasher.internal.paths import patched_dir, web_model_dir


def parse_args() -> argparse.Namespace:
    """Parse the copy-to-web command line. The command takes no model id."""
    parser = argparse.ArgumentParser(
        description="Copy patched models into web/public/models.",
    )
    return parser.parse_args()


def copy_model(model: ModelSpec) -> None:
    """Copy one patched model into the Vite public folder."""
    src = patched_dir(model)
    if not src.is_dir():
        raise FileNotFoundError(
            f"Patched model is missing in {src}. Run uv run patch first."
        )
    copy_to_web(src, web_model_dir(model))
    print(f"Copied patched model to {web_model_dir(model)}")


def copy_to_web(src: Path, dst: Path) -> Path:
    """Replace dst with a copy of src so Vite can serve the patched model."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)
    return dst


def main() -> None:
    """Copy every patched built-in model into web/public."""
    parse_args()

    try:
        for model in MODELS:
            print(f"Copying {model.display_name}")
            copy_model(model)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
