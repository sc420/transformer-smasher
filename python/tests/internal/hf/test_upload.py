from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from transformer_smasher.internal.hf.upload import (
    check_hub_login,
    check_patched_files,
    get_repo_id,
    stage_hub_folder,
    upload_hub_folder,
)
from transformer_smasher.internal.models import LLAMA_1B


def _write_sources(root: Path) -> tuple[Path, Path, Path]:
    onnx_dir = root / "onnx"
    tokenizer_dir = root / "tokenizer"
    weights_dir = root / "weights"
    onnx_dir.mkdir()
    tokenizer_dir.mkdir()
    weights_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"onnx")
    (onnx_dir / "model.onnx.data").write_bytes(b"weights")
    (tokenizer_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tokenizer_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (tokenizer_dir / "config.json").write_text("{}", encoding="utf-8")
    (tokenizer_dir / "generation_config.json").write_text("{}", encoding="utf-8")
    (tokenizer_dir / "chat_template.jinja").write_text("template", encoding="utf-8")
    (weights_dir / "LICENSE").write_text("Apache License", encoding="utf-8")
    return onnx_dir, tokenizer_dir, weights_dir


def test_get_repo_id_owner_name_returns_cleaned() -> None:
    assert get_repo_id(" sc420/Llama-3.2-1B-smasher-onnx ") == (
        "sc420/Llama-3.2-1B-smasher-onnx"
    )


def test_get_repo_id_missing_slash_raises() -> None:
    with pytest.raises(ValueError, match="owner/name"):
        get_repo_id("Llama-3.2-1B-smasher-onnx")


def test_get_repo_id_extra_slash_raises() -> None:
    with pytest.raises(ValueError, match="owner/name"):
        get_repo_id("sc420/extra/name")


def test_check_hub_login_missing_token_raises() -> None:
    with (
        patch("transformer_smasher.internal.hf.upload.get_token", return_value=None),
        pytest.raises(RuntimeError, match="hf auth login"),
    ):
        check_hub_login()


def test_check_patched_files_missing_onnx_raises(tmp_path: Path) -> None:
    onnx_dir, tokenizer_dir, _weights_dir = _write_sources(tmp_path)
    (onnx_dir / "model.onnx.data").unlink()

    with pytest.raises(FileNotFoundError, match="patch"):
        check_patched_files(onnx_dir, tokenizer_dir)


def test_stage_hub_folder_writes_runtime_layout(tmp_path: Path) -> None:
    onnx_dir, tokenizer_dir, weights_dir = _write_sources(tmp_path)
    dst = tmp_path / "hub"
    dst.mkdir()
    (dst / "stale.txt").write_text("old", encoding="utf-8")

    stage_hub_folder(dst, LLAMA_1B, onnx_dir, tokenizer_dir, weights_dir)

    assert (dst / "onnxruntime-genai" / "model.onnx").read_bytes() == b"onnx"
    assert (dst / "onnxruntime-genai" / "model.onnx.data").read_bytes() == b"weights"
    assert (dst / "tokenizer.json").read_text(encoding="utf-8") == "{}"
    assert (dst / "README.md").is_file()
    assert (dst / "LICENSE.txt").is_file()
    assert not (dst / "stale.txt").exists()


def test_upload_hub_folder_creates_repo_then_uploads(tmp_path: Path) -> None:
    api = MagicMock()
    with patch("transformer_smasher.internal.hf.upload.HfApi", return_value=api):
        url = upload_hub_folder(tmp_path, "sc420/Llama-3.2-1B-smasher-onnx", LLAMA_1B)

    api.create_repo.assert_called_once_with(
        repo_id="sc420/Llama-3.2-1B-smasher-onnx",
        repo_type="model",
        exist_ok=True,
        private=False,
    )
    api.upload_folder.assert_called_once()
    assert url == "https://huggingface.co/sc420/Llama-3.2-1B-smasher-onnx"
