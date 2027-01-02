from pathlib import Path
from unittest.mock import patch

from transformer_smasher.internal.hf.download import (
    ALLOW_PATTERNS,
    ensure_downloaded_model,
)


def test_ensure_downloaded_model_existing_files_skips_download(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with patch(
        "transformer_smasher.internal.hf.download.snapshot_download"
    ) as download:
        assert (
            ensure_downloaded_model("unsloth/Llama-3.2-1B-Instruct", tmp_path)
            == tmp_path
        )
    download.assert_not_called()


def test_ensure_downloaded_model_sharded_weights_skips_download(
    tmp_path: Path,
) -> None:
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with patch(
        "transformer_smasher.internal.hf.download.snapshot_download"
    ) as download:
        assert ensure_downloaded_model("Qwen/Qwen2.5-3B-Instruct", tmp_path) == tmp_path
    download.assert_not_called()


def test_ensure_downloaded_model_missing_files_downloads(tmp_path: Path) -> None:
    with patch(
        "transformer_smasher.internal.hf.download.snapshot_download"
    ) as download:
        ensure_downloaded_model("Qwen/Qwen2.5-3B-Instruct", tmp_path)
    download.assert_called_once()
    kwargs = download.call_args.kwargs
    assert kwargs["repo_id"] == "Qwen/Qwen2.5-3B-Instruct"
    assert kwargs["allow_patterns"] == list(ALLOW_PATTERNS)
