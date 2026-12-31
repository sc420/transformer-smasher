from unittest.mock import patch

import pytest

from transformer_smasher.export_onnx import main, parse_args
from transformer_smasher.internal.models import LLAMA_1B, MODELS


def test_parse_args_omitted_model_returns_none() -> None:
    with patch("sys.argv", ["export-onnx"]):
        args = parse_args()
    assert args.model is None


def test_parse_args_model_id_returns_namespace() -> None:
    with patch("sys.argv", ["export-onnx", "smollm2-360m"]):
        args = parse_args()
    assert args.model == "smollm2-360m"


def test_main_exports_every_model_when_id_omitted() -> None:
    with (
        patch("sys.argv", ["export-onnx"]),
        patch("transformer_smasher.export_onnx.export_model") as export,
    ):
        main()
    assert [call.args[0] for call in export.call_args_list] == list(MODELS)


def test_main_exports_one_model() -> None:
    with (
        patch("sys.argv", ["export-onnx", "llama-1b"]),
        patch("transformer_smasher.export_onnx.export_model") as export,
    ):
        main()
    export.assert_called_once_with(LLAMA_1B)


def test_main_unknown_model_exits() -> None:
    with (
        patch("sys.argv", ["export-onnx", "llama-3b"]),
        patch("transformer_smasher.export_onnx.export_model") as export,
        pytest.raises(SystemExit, match="Unknown model"),
    ):
        main()
    export.assert_not_called()
