from pathlib import Path
from unittest.mock import patch

import pytest

from transformer_smasher.copy_to_web import copy_model, main, parse_args
from transformer_smasher.internal.models import LLAMA_1B, MODELS


def test_parse_args_no_args_returns_namespace() -> None:
    with patch("sys.argv", ["copy-to-web"]):
        args = parse_args()
    assert vars(args) == {}


def test_main_copies_every_model() -> None:
    with (
        patch("sys.argv", ["copy-to-web"]),
        patch("transformer_smasher.copy_to_web.copy_model") as copy,
    ):
        main()
    assert [call.args[0] for call in copy.call_args_list] == list(MODELS)


def test_copy_model_missing_patch_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "transformer_smasher.copy_to_web.patched_dir",
        lambda _model: tmp_path / "missing",
    )
    with pytest.raises(FileNotFoundError, match="patch first"):
        copy_model(LLAMA_1B)


def test_main_missing_patch_exits() -> None:
    with (
        patch("sys.argv", ["copy-to-web"]),
        patch(
            "transformer_smasher.copy_to_web.copy_model",
            side_effect=FileNotFoundError("Run uv run patch first."),
        ),
        pytest.raises(SystemExit, match="patch first"),
    ):
        main()
