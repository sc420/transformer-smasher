from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from transformer_smasher.internal.hub_upload import (
    LICENSE_NAME,
    NOTICE_NAME,
    NOTICE_TEXT,
    llama32_license_text,
    model_card,
    require_hub_login,
    require_patched_files,
    require_repo_id,
    stage_hub_folder,
    upload_hub_folder,
)
from transformer_smasher.upload_hf import main, parse_args


def _write_sources(root: Path) -> tuple[Path, Path]:
    onnx_dir = root / "onnx"
    tokenizer_dir = root / "tokenizer"
    onnx_dir.mkdir()
    tokenizer_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"onnx")
    (onnx_dir / "model.onnx.data").write_bytes(b"weights")
    (tokenizer_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tokenizer_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (tokenizer_dir / "config.json").write_text("{}", encoding="utf-8")
    (tokenizer_dir / "generation_config.json").write_text("{}", encoding="utf-8")
    (tokenizer_dir / "chat_template.jinja").write_text("template", encoding="utf-8")
    return onnx_dir, tokenizer_dir


def test_require_repo_id_owner_name_returns_cleaned() -> None:
    assert require_repo_id(" sc420/Llama-3.2-1B-smasher-onnx ") == (
        "sc420/Llama-3.2-1B-smasher-onnx"
    )


def test_require_repo_id_missing_slash_raises() -> None:
    with pytest.raises(ValueError, match="owner/name"):
        require_repo_id("Llama-3.2-1B-smasher-onnx")


def test_require_repo_id_extra_slash_raises() -> None:
    with pytest.raises(ValueError, match="owner/name"):
        require_repo_id("sc420/extra/name")


def test_require_patched_files_missing_onnx_raises(tmp_path: Path) -> None:
    onnx_dir, tokenizer_dir = _write_sources(tmp_path)
    (onnx_dir / "model.onnx.data").unlink()
    with pytest.raises(FileNotFoundError, match="export-onnx"):
        require_patched_files(onnx_dir, tokenizer_dir)


def test_stage_hub_folder_writes_runtime_layout(tmp_path: Path) -> None:
    onnx_dir, tokenizer_dir = _write_sources(tmp_path)
    dest = tmp_path / "hub"
    dest.mkdir()
    (dest / "stale.txt").write_text("old", encoding="utf-8")
    stage_hub_folder(dest, onnx_dir, tokenizer_dir)
    assert (dest / "onnxruntime-genai" / "model.onnx").read_bytes() == b"onnx"
    assert (dest / "onnxruntime-genai" / "model.onnx.data").read_bytes() == b"weights"
    assert (dest / "tokenizer.json").read_text(encoding="utf-8") == "{}"
    assert (dest / "config.json").read_text(encoding="utf-8") == "{}"
    assert (dest / "generation_config.json").read_text(encoding="utf-8") == "{}"
    assert (dest / "chat_template.jinja").read_text(encoding="utf-8") == "template"
    assert (dest / LICENSE_NAME).read_text(encoding="utf-8") == llama32_license_text()
    assert (dest / NOTICE_NAME).read_text(encoding="utf-8") == NOTICE_TEXT
    assert "license: llama3.2" in (dest / "README.md").read_text(encoding="utf-8")
    assert not (dest / "stale.txt").exists()
    assert not (dest / "onnxruntime-genai" / "model.onnx_data").exists()


def test_model_card_keeps_onnx_data_name() -> None:
    card = model_card()
    assert "model.onnx.data" in card
    assert "packed smash inputs" in card
    assert "Built with Llama." in card
    assert "meta-llama/Llama-3.2-1B-Instruct" in card


def test_llama32_license_text_contains_notice_sentence() -> None:
    text = llama32_license_text()
    assert "LLAMA 3.2 COMMUNITY LICENSE AGREEMENT" in text
    assert "Notice" in text


def test_require_hub_login_missing_token_raises() -> None:
    with (
        patch("transformer_smasher.internal.hub_upload.get_token", return_value=None),
        pytest.raises(RuntimeError, match="hf auth login"),
    ):
        require_hub_login()


def test_require_hub_login_present_token_passes() -> None:
    with patch(
        "transformer_smasher.internal.hub_upload.get_token", return_value="hf_test"
    ):
        require_hub_login()


def test_upload_hub_folder_calls_hf_api(tmp_path: Path) -> None:
    api = MagicMock()
    with patch("transformer_smasher.internal.hub_upload.HfApi", return_value=api):
        url = upload_hub_folder(tmp_path, "sc420/Llama-3.2-1B-smasher-onnx")
    api.upload_folder.assert_called_once()
    kwargs = api.upload_folder.call_args.kwargs
    assert kwargs["folder_path"] == str(tmp_path)
    assert kwargs["repo_id"] == "sc420/Llama-3.2-1B-smasher-onnx"
    assert kwargs["repo_type"] == "model"
    assert url == "https://huggingface.co/sc420/Llama-3.2-1B-smasher-onnx"


def test_parse_args_repo_id_returns_namespace() -> None:
    with patch("sys.argv", ["upload-to-hf", "sc420/Llama-3.2-1B-smasher-onnx"]):
        args = parse_args()
    assert args.repo_id == "sc420/Llama-3.2-1B-smasher-onnx"


def test_main_stages_then_uploads(tmp_path: Path) -> None:
    staged = tmp_path / "hub"
    with (
        patch(
            "transformer_smasher.upload_hf.require_repo_id", return_value="sc420/repo"
        ),
        patch("transformer_smasher.upload_hf.require_hub_login"),
        patch(
            "transformer_smasher.upload_hf.stage_hub_folder", return_value=staged
        ) as stage,
        patch(
            "transformer_smasher.upload_hf.upload_hub_folder",
            return_value="https://huggingface.co/sc420/repo",
        ) as upload,
        patch("sys.argv", ["upload-to-hf", "sc420/repo"]),
    ):
        main()
    stage.assert_called_once()
    upload.assert_called_once_with(staged, "sc420/repo")


def test_main_missing_login_exits() -> None:
    with (
        patch("sys.argv", ["upload-to-hf", "sc420/repo"]),
        patch(
            "transformer_smasher.upload_hf.require_hub_login",
            side_effect=RuntimeError("No Hugging Face token found."),
        ),
        pytest.raises(SystemExit, match="No Hugging Face token found."),
    ):
        main()
