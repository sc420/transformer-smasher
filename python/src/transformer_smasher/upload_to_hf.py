"""Upload the patched browser ONNX to a Hugging Face model repo."""

import argparse
import tempfile
from pathlib import Path

from transformer_smasher.internal.hub_upload import (
    require_hub_login,
    require_repo_id,
    stage_hub_folder,
    upload_hub_folder,
)
from transformer_smasher.internal.models import model_ids, require_model
from transformer_smasher.internal.paths import patched_onnx_dir


def parse_args() -> argparse.Namespace:
    """Parse the model id and Hub repo id from the command line."""
    parser = argparse.ArgumentParser(
        description="Upload the patched ONNX and tokenizer to Hugging Face.",
    )
    parser.add_argument(
        "model",
        help=f"Model id or folder. Ids: {model_ids()}",
    )
    parser.add_argument(
        "repo_id",
        help="Hub model repo, for example sc420/Llama-3.2-1B-smasher-onnx",
    )
    return parser.parse_args()


def main() -> None:
    """Stage the patched files, then upload them to the given Hub repo."""
    args = parse_args()
    try:
        model = require_model(args.model)
        repo_id = require_repo_id(args.repo_id)
        require_hub_login()
        with tempfile.TemporaryDirectory() as tmp:
            stage = stage_hub_folder(Path(tmp) / "hub", model)
            url = upload_hub_folder(stage, repo_id, model)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(f"Uploaded patched model from {patched_onnx_dir(model)}")
    print(url)
    print(f"{url}/resolve/main/onnxruntime-genai/model.onnx")
    print(f"{url}/resolve/main/onnxruntime-genai/model.onnx.data")
    print(f"{url}/resolve/main/tokenizer.json")


if __name__ == "__main__":
    main()
