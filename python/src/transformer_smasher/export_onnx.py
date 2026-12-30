"""Export a 4-bit WebGPU ONNX model and insert the packed smash feeds."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from transformer_smasher.internal.copy_web import copy_to_web
from transformer_smasher.internal.download import ensure_model
from transformer_smasher.internal.onnx_patch import insert_smash_feeds
from transformer_smasher.internal.paths import (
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
        insert_smash_feeds(
            src=work_dir / "model.onnx",
            dst=PATCHED_ONNX_DIR / "model.onnx",
        )
        shutil.copy2(work_dir / "model.onnx.data", PATCHED_ONNX_DIR / "model.onnx.data")
    PATCHED_TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(BASE_DIR / name, PATCHED_TOKENIZER_DIR / name)
    copy_to_web(PATCHED_ROOT, WEB_MODELS_DIR)
    print(f"Wrote patched model to {PATCHED_DIR}")
    print(f"Copied patched model to {WEB_MODELS_DIR}")


if __name__ == "__main__":
    main()
