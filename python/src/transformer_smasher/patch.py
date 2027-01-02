"""Build 4-bit WebGPU ONNX and insert the packed smash feeds."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from transformer_smasher.internal.browser_files import copy_browser_files
from transformer_smasher.internal.hf.download import ensure_downloaded_model
from transformer_smasher.internal.models import MODELS, ModelSpec
from transformer_smasher.internal.onnx.patch import insert_smash_feeds
from transformer_smasher.internal.paths import (
    base_dir,
    patched_dir,
    patched_onnx_dir,
    patched_tokenizer_dir,
)


def parse_args() -> argparse.Namespace:
    """Parse the patch command line. The command takes no model id."""
    parser = argparse.ArgumentParser(
        description="Build 4-bit WebGPU ONNX and add packed smash feeds.",
    )
    return parser.parse_args()


def patch_model(model: ModelSpec) -> None:
    """Build the healthy graph, then write the patched model files."""
    weights = base_dir(model)
    onnx_dir = patched_onnx_dir(model)
    tokenizer_dir = patched_tokenizer_dir(model)
    ensure_downloaded_model(model.weights, weights)

    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        cmd = [
            sys.executable,
            "-m",
            "onnxruntime_genai.models.builder",
            "-i",
            str(weights),
            "-o",
            str(work_dir),
            "-p",
            "int4",
            "-e",
            "webgpu",
            "--extra_options",
            "shared_embeddings=true",
            # Some desktop GPUs, including the Cursor browser, lack shader-f16.
            "use_webgpu_fp32=true",
        ]
        subprocess.run(cmd, check=True)

        onnx_dir.mkdir(parents=True, exist_ok=True)
        insert_smash_feeds(
            src=work_dir / "model.onnx",
            dst=onnx_dir / "model.onnx",
        )
        shutil.copy2(work_dir / "model.onnx.data", onnx_dir / "model.onnx.data")

    copy_browser_files(weights, tokenizer_dir)
    print(f"Wrote patched model to {patched_dir(model)}")


def main() -> None:
    """Patch every built-in model."""
    parse_args()

    try:
        for model in MODELS:
            print(f"Patching {model.display_name}")
            patch_model(model)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
