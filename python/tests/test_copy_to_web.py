from pathlib import Path
from unittest.mock import patch

import pytest

from transformer_smasher.copy_to_web import copy_model, main, replace_dir
from transformer_smasher.internal.models import LLAMA_1B, MODELS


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


def test_replace_dir_existing_dst_replaces_tree(tmp_path: Path) -> None:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    (src / "model.onnx").write_bytes(b"new")
    dst.mkdir()
    (dst / "stale.txt").write_text("old", encoding="utf-8")

    replace_dir(src, dst)

    assert (dst / "model.onnx").read_bytes() == b"new"
    assert not (dst / "stale.txt").exists()
