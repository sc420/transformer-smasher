from unittest.mock import patch

import pytest

from transformer_smasher.internal.models import MODELS
from transformer_smasher.patch import main, parse_args


def test_parse_args_no_args_returns_namespace() -> None:
    with patch("sys.argv", ["patch"]):
        args = parse_args()
    assert vars(args) == {}


def test_main_patches_every_model() -> None:
    with (
        patch("sys.argv", ["patch"]),
        patch("transformer_smasher.patch.patch_model") as patch_model,
    ):
        main()
    assert [call.args[0] for call in patch_model.call_args_list] == list(MODELS)


def test_main_patch_error_exits() -> None:
    with (
        patch("sys.argv", ["patch"]),
        patch(
            "transformer_smasher.patch.patch_model",
            side_effect=RuntimeError("builder failed"),
        ),
        pytest.raises(SystemExit, match="builder failed"),
    ):
        main()
