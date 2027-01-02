from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from transformer_smasher.internal.hub_upload import (
    LICENSE_NAME,
    NOTICE_NAME,
    NOTICE_TEXT,
    apache_license_text,
    llama32_license_text,
    model_card,
    require_hub_login,
    require_patched_files,
    require_repo_id,
    stage_hub_folder,
    upload_hub_folder,
)
from transformer_smasher.internal.models import (
    LLAMA_1B,
    QWEN_3B,
    SMOLLM2_360M,
)
from transformer_smasher.upload_to_hf import main, parse_args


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
    onnx_dir, tokenizer_dir, _weights_dir = _write_sources(tmp_path)
    (onnx_dir / "model.onnx.data").unlink()
    with pytest.raises(FileNotFoundError, match="patch"):
        require_patched_files(onnx_dir, tokenizer_dir)


def test_stage_hub_folder_writes_runtime_layout(tmp_path: Path) -> None:
    onnx_dir, tokenizer_dir, weights_dir = _write_sources(tmp_path)
    dest = tmp_path / "hub"
    dest.mkdir()
    (dest / "stale.txt").write_text("old", encoding="utf-8")
    stage_hub_folder(dest, LLAMA_1B, onnx_dir, tokenizer_dir, weights_dir)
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


def test_stage_hub_folder_copies_apache_license(tmp_path: Path) -> None:
    onnx_dir, tokenizer_dir, weights_dir = _write_sources(tmp_path)
    dest = tmp_path / "hub"
    stage_hub_folder(dest, SMOLLM2_360M, onnx_dir, tokenizer_dir, weights_dir)
    assert (dest / "LICENSE").read_text(encoding="utf-8") == "Apache License"
    assert not (dest / NOTICE_NAME).exists()
    card = (dest / "README.md").read_text(encoding="utf-8")
    assert "license: apache-2.0" in card
    assert "Built with Llama." not in card


def test_stage_hub_folder_missing_apache_license_uses_bundled_text(
    tmp_path: Path,
) -> None:
    onnx_dir, tokenizer_dir, weights_dir = _write_sources(tmp_path)
    (weights_dir / "LICENSE").unlink()
    dest = tmp_path / "hub"
    stage_hub_folder(dest, SMOLLM2_360M, onnx_dir, tokenizer_dir, weights_dir)
    assert (dest / "LICENSE").read_text(encoding="utf-8") == apache_license_text()


def test_stage_hub_folder_missing_research_license_raises(tmp_path: Path) -> None:
    onnx_dir, tokenizer_dir, weights_dir = _write_sources(tmp_path)
    (weights_dir / "LICENSE").unlink()
    with pytest.raises(FileNotFoundError, match="LICENSE"):
        stage_hub_folder(
            tmp_path / "hub", QWEN_3B, onnx_dir, tokenizer_dir, weights_dir
        )


def test_model_card_keeps_onnx_data_name() -> None:
    card = model_card(LLAMA_1B)
    assert "model.onnx.data" in card
    assert "smash inputs" in card
    assert "Built with Llama." in card
    assert "meta-llama/Llama-3.2-1B-Instruct" in card


def test_model_card_qwen_3b_uses_research_license() -> None:
    card = model_card(QWEN_3B)
    assert "license: other" in card
    assert "license_name: qwen-research" in card
    assert "Qwen/Qwen2.5-3B-Instruct" in card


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


def test_upload_hub_folder_creates_repo_then_uploads(tmp_path: Path) -> None:
    api = MagicMock()
    with patch("transformer_smasher.internal.hub_upload.HfApi", return_value=api):
        url = upload_hub_folder(tmp_path, "sc420/Llama-3.2-1B-smasher-onnx", LLAMA_1B)
    api.create_repo.assert_called_once_with(
        repo_id="sc420/Llama-3.2-1B-smasher-onnx",
        repo_type="model",
        exist_ok=True,
        private=False,
    )
    api.upload_folder.assert_called_once()
    kwargs = api.upload_folder.call_args.kwargs
    assert kwargs["folder_path"] == str(tmp_path)
    assert kwargs["repo_id"] == "sc420/Llama-3.2-1B-smasher-onnx"
    assert kwargs["repo_type"] == "model"
    assert url == "https://huggingface.co/sc420/Llama-3.2-1B-smasher-onnx"


def test_parse_args_model_and_repo_id_returns_namespace() -> None:
    with patch(
        "sys.argv",
        ["upload-to-hf", "llama-1b", "sc420/Llama-3.2-1B-smasher-onnx"],
    ):
        args = parse_args()
    assert args.model == "llama-1b"
    assert args.repo_id == "sc420/Llama-3.2-1B-smasher-onnx"


def test_main_stages_then_uploads(tmp_path: Path) -> None:
    staged = tmp_path / "hub"
    with (
        patch(
            "transformer_smasher.upload_to_hf.require_repo_id",
            return_value="sc420/repo",
        ),
        patch("transformer_smasher.upload_to_hf.require_hub_login"),
        patch(
            "transformer_smasher.upload_to_hf.stage_hub_folder", return_value=staged
        ) as stage,
        patch(
            "transformer_smasher.upload_to_hf.upload_hub_folder",
            return_value="https://huggingface.co/sc420/repo",
        ) as upload,
        patch("sys.argv", ["upload-to-hf", "llama-1b", "sc420/repo"]),
    ):
        main()
    stage.assert_called_once()
    upload.assert_called_once_with(staged, "sc420/repo", LLAMA_1B)


def test_main_missing_login_exits() -> None:
    with (
        patch("sys.argv", ["upload-to-hf", "llama-1b", "sc420/repo"]),
        patch(
            "transformer_smasher.upload_to_hf.require_hub_login",
            side_effect=RuntimeError("No Hugging Face token found."),
        ),
        pytest.raises(SystemExit, match="No Hugging Face token found."),
    ):
        main()
