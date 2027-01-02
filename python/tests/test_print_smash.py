from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from transformer_smasher.internal.models import LLAMA_1B, MODELS, ModelSpec
from transformer_smasher.internal.prompts import SMASH_PROMPT
from transformer_smasher.print_smash import main, print_model_smash


def test_main_prints_every_model() -> None:
    with (
        patch("sys.argv", ["print-smash"]),
        patch(
            "transformer_smasher.print_smash.print_model_smash",
            return_value=True,
        ) as print_model,
    ):
        main()

    assert [call.args[0] for call in print_model.call_args_list] == list(MODELS)


def test_main_unchanged_answer_exits() -> None:
    def smash_changed(model: ModelSpec) -> bool:
        return model.id != LLAMA_1B.id

    with (
        patch("sys.argv", ["print-smash"]),
        patch(
            "transformer_smasher.print_smash.print_model_smash",
            side_effect=smash_changed,
        ),
        pytest.raises(SystemExit, match="Llama 3.2 1B Instruct"),
    ):
        main()


def test_main_missing_patch_exits() -> None:
    with (
        patch("sys.argv", ["print-smash"]),
        patch(
            "transformer_smasher.print_smash.print_model_smash",
            side_effect=FileNotFoundError("Run uv run patch first."),
        ),
        pytest.raises(SystemExit, match="patch first"),
    ):
        main()


def test_print_model_smash_changed_answer_returns_true() -> None:
    with (
        patch(
            "transformer_smasher.print_smash.load_tokenizer",
            return_value=MagicMock(),
        ),
        patch(
            "transformer_smasher.print_smash.load_patched_session",
            return_value=MagicMock(),
        ),
        patch(
            "transformer_smasher.print_smash.read_eos_ids",
            return_value=frozenset({1}),
        ),
        patch("transformer_smasher.print_smash.session_num_layers", return_value=2),
        patch(
            "transformer_smasher.print_smash.smash_numpy_dtype",
            return_value=np.float32,
        ),
        patch(
            "transformer_smasher.print_smash.greedy_onnx_answer",
            side_effect=_healthy_then_smashed,
        ),
    ):
        assert print_model_smash(LLAMA_1B) is True


def test_print_model_smash_unchanged_answer_returns_false() -> None:
    with (
        patch(
            "transformer_smasher.print_smash.load_tokenizer",
            return_value=MagicMock(),
        ),
        patch(
            "transformer_smasher.print_smash.load_patched_session",
            return_value=MagicMock(),
        ),
        patch(
            "transformer_smasher.print_smash.read_eos_ids",
            return_value=frozenset({1}),
        ),
        patch("transformer_smasher.print_smash.session_num_layers", return_value=2),
        patch(
            "transformer_smasher.print_smash.smash_numpy_dtype",
            return_value=np.float32,
        ),
        patch(
            "transformer_smasher.print_smash.greedy_onnx_answer",
            return_value="same",
        ),
    ):
        assert print_model_smash(LLAMA_1B) is False


def _healthy_then_smashed(
    _session: object,
    _tokenizer: object,
    prompt: str,
    _eos_ids: object,
    smash_feeds: dict[str, np.ndarray],
    **_kwargs: object,
) -> str:
    if prompt == SMASH_PROMPT and float(smash_feeds["attn_scale"][0]) == 0.0:
        return "smashed"
    return "healthy"
