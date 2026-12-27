from transformer_destroyer.internal.paths import (
    BASE_DIR,
    PATCHED_DIR,
    PATCHED_ONNX_DIR,
    PATCHED_ROOT,
    PATCHED_TOKENIZER_DIR,
    REPO_ROOT,
    WEB_MODELS_DIR,
)


def test_paths_live_under_repo_models() -> None:
    model = "Llama-3.2-1B-Instruct"
    assert REPO_ROOT / "models" / "base" / model == BASE_DIR
    assert REPO_ROOT / "models" / "patched" == PATCHED_ROOT
    assert PATCHED_ROOT / model == PATCHED_DIR
    assert PATCHED_DIR / "onnxruntime-genai" == PATCHED_ONNX_DIR
    assert PATCHED_DIR / "huggingface" == PATCHED_TOKENIZER_DIR
    assert REPO_ROOT / "web" / "public" / "models" == WEB_MODELS_DIR
