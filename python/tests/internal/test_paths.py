from transformer_smasher.internal.models import QWEN_15B
from transformer_smasher.internal.paths import (
    REPO_ROOT,
    base_dir,
    patched_dir,
    patched_onnx_dir,
    patched_tokenizer_dir,
    web_model_dir,
)


def test_model_paths_live_under_repo_folders() -> None:
    folder = QWEN_15B.folder

    assert base_dir(QWEN_15B) == REPO_ROOT / "models" / "base" / folder
    assert patched_dir(QWEN_15B) == REPO_ROOT / "models" / "patched" / folder
    assert patched_onnx_dir(QWEN_15B) == patched_dir(QWEN_15B) / "onnxruntime-genai"
    assert patched_tokenizer_dir(QWEN_15B) == patched_dir(QWEN_15B) / "huggingface"
    assert web_model_dir(QWEN_15B) == REPO_ROOT / "web" / "public" / "models" / folder
