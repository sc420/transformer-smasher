from unittest.mock import patch

import pytest

from transformer_smasher.internal.models import MODELS
from transformer_smasher.print_smash import main, parse_args


def test_parse_args_no_args_returns_namespace() -> None:
    with patch("sys.argv", ["print-smash"]):
        args = parse_args()
    assert vars(args) == {}


def test_main_checks_every_model() -> None:
    with (
        patch("sys.argv", ["print-smash"]),
        patch(
            "transformer_smasher.print_smash.print_model_smash", return_value=True
        ) as check,
    ):
        main()
    assert [call.args[0] for call in check.call_args_list] == list(MODELS)


def test_main_unchanged_answer_exits() -> None:
    with (
        patch("sys.argv", ["print-smash"]),
        patch(
            "transformer_smasher.print_smash.print_model_smash",
            side_effect=[True, False, True, True],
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
