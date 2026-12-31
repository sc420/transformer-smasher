from transformer_smasher.internal.models import LLAMA_1B, QWEN_15B
from transformer_smasher.internal.paths import (
    PATCHED_ROOT,
    REPO_ROOT,
    WEB_MODELS_DIR,
    base_dir,
    patched_dir,
    patched_onnx_dir,
    patched_tokenizer_dir,
    web_model_dir,
)


def test_paths_live_under_repo_models() -> None:
    assert REPO_ROOT / "models" / "patched" == PATCHED_ROOT
    assert REPO_ROOT / "web" / "public" / "models" == WEB_MODELS_DIR


def test_model_paths_follow_the_folder_name() -> None:
    folder = QWEN_15B.folder
    assert base_dir(QWEN_15B) == REPO_ROOT / "models" / "base" / folder
    assert patched_dir(QWEN_15B) == PATCHED_ROOT / folder
    assert patched_onnx_dir(QWEN_15B) == PATCHED_ROOT / folder / "onnxruntime-genai"
    assert patched_tokenizer_dir(QWEN_15B) == PATCHED_ROOT / folder / "huggingface"
    assert web_model_dir(QWEN_15B) == WEB_MODELS_DIR / folder
    assert base_dir(LLAMA_1B) == REPO_ROOT / "models" / "base" / LLAMA_1B.folder
