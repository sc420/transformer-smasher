import pytest

from transformer_smasher.internal.models import (
    DEFAULT_MODEL,
    LLAMA_1B,
    MODELS,
    QWEN_3B,
    require_model,
)


def test_require_model_id_returns_spec() -> None:
    assert require_model(" llama-1b ") == LLAMA_1B


def test_require_model_folder_returns_spec() -> None:
    assert require_model("Qwen2.5-3B-Instruct") == QWEN_3B


def test_require_model_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        require_model("llama-3b")


def test_models_keep_unique_ids_and_folders() -> None:
    ids = [model.id for model in MODELS]
    folders = [model.folder for model in MODELS]
    assert len(ids) == len(set(ids))
    assert len(folders) == len(set(folders))
    assert DEFAULT_MODEL == LLAMA_1B
