from pathlib import Path
from unittest.mock import patch

import pytest

from transformer_smasher.internal.models import LLAMA_1B
from transformer_smasher.upload_to_hf import main


def test_main_stages_then_uploads(tmp_path: Path) -> None:
    staged = tmp_path / "hub"
    with (
        patch(
            "transformer_smasher.upload_to_hf.get_repo_id",
            return_value="sc420/repo",
        ),
        patch("transformer_smasher.upload_to_hf.check_hub_login"),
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
            "transformer_smasher.upload_to_hf.check_hub_login",
            side_effect=RuntimeError("No Hugging Face token found."),
        ),
        pytest.raises(SystemExit, match="No Hugging Face token found."),
    ):
        main()
