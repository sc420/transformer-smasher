"""Export a 4-bit WebGPU ONNX model and insert the attn_scale knob."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from transformer_destroyer.internal.constants import SMASH_LAYER
from transformer_destroyer.internal.copy_web import copy_to_web
from transformer_destroyer.internal.download import ensure_model
from transformer_destroyer.internal.onnx_patch import insert_attn_scale
from transformer_destroyer.internal.paths import (
    BASE_DIR,
    PATCHED_DIR,
    PATCHED_ONNX_DIR,
    PATCHED_ROOT,
    PATCHED_TOKENIZER_DIR,
    WEB_MODELS_DIR,
)


def main() -> None:
    """Build the healthy graph, then write the patched browser model."""
    ensure_model()
    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        cmd = [
            sys.executable,
            "-m",
            "onnxruntime_genai.models.builder",
            "-i",
            str(BASE_DIR),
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

        PATCHED_ONNX_DIR.mkdir(parents=True, exist_ok=True)
        insert_attn_scale(
            work_dir / "model.onnx",
            PATCHED_ONNX_DIR / "model.onnx",
            layer_index=SMASH_LAYER,
        )
        shutil.copy2(work_dir / "model.onnx.data", PATCHED_ONNX_DIR / "model.onnx.data")
    PATCHED_TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(BASE_DIR / name, PATCHED_TOKENIZER_DIR / name)
    copy_to_web(PATCHED_ROOT, WEB_MODELS_DIR)
    print(f"Wrote patched model to {PATCHED_DIR}")
    print(f"Copied patched model to {WEB_MODELS_DIR}")
    print(f"Smash layer: {SMASH_LAYER}")


if __name__ == "__main__":
    main()
