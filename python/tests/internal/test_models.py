import pytest

from transformer_smasher.internal.models import (
    LLAMA_1B,
    MODELS,
    QWEN_3B,
    get_model,
)


def test_get_model_id_returns_spec() -> None:
    model = get_model(" llama-1b ")

    assert model == LLAMA_1B


def test_get_model_folder_returns_spec() -> None:
    model = get_model("Qwen2.5-3B-Instruct")

    assert model == QWEN_3B


def test_get_model_unknown_id_raises() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        get_model("llama-3b")


def test_models_keep_unique_ids_and_folders() -> None:
    ids = [model.id for model in MODELS]
    folders = [model.folder for model in MODELS]

    assert len(ids) == len(set(ids))
    assert len(folders) == len(set(folders))
