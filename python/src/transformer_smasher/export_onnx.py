"""Export a 4-bit WebGPU ONNX model and insert the packed smash feeds."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from transformer_smasher.internal.browser_files import copy_browser_files
from transformer_smasher.internal.copy_web import copy_to_web
from transformer_smasher.internal.download import ensure_model
from transformer_smasher.internal.models import (
    MODELS,
    ModelSpec,
    model_ids,
    require_model,
)
from transformer_smasher.internal.onnx_patch import insert_smash_feeds
from transformer_smasher.internal.paths import (
    base_dir,
    patched_dir,
    patched_onnx_dir,
    patched_tokenizer_dir,
    web_model_dir,
)


def parse_args() -> argparse.Namespace:
    """Parse an optional model id. No id exports every built-in model."""
    parser = argparse.ArgumentParser(
        description="Build 4-bit WebGPU ONNX and add packed smash feeds.",
    )
    parser.add_argument(
        "model",
        nargs="?",
        help=f"Model id or folder. Omit to export all. Ids: {model_ids()}",
    )
    return parser.parse_args()


def export_model(model: ModelSpec) -> None:
    """Build the healthy graph, then write the patched browser model."""
    weights = base_dir(model)
    onnx_dir = patched_onnx_dir(model)
    tokenizer_dir = patched_tokenizer_dir(model)
    ensure_model(model.weights, weights)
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
    copy_to_web(patched_dir(model), web_model_dir(model))
    print(f"Wrote patched model to {patched_dir(model)}")
    print(f"Copied patched model to {web_model_dir(model)}")


def main() -> None:
    """Export one built-in model, or every built-in model when no id is given."""
    args = parse_args()
    try:
        models = MODELS if args.model is None else (require_model(args.model),)
        for model in models:
            print(f"Exporting {model.display_name}")
            export_model(model)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
