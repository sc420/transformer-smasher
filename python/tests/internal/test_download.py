from pathlib import Path
from unittest.mock import patch

from transformer_destroyer.internal.download import ensure_model


def test_ensure_model_existing_files_skips_download(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert ensure_model(tmp_path) == tmp_path


def test_ensure_model_downloads_when_missing(tmp_path: Path) -> None:
    with patch("transformer_destroyer.internal.download.snapshot_download") as download:
        ensure_model(tmp_path)
    download.assert_called_once()
