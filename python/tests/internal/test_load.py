from pathlib import Path
from unittest.mock import MagicMock, patch

from transformer_smasher.internal.load import load_tokenizer


def test_load_tokenizer_missing_pad_token_uses_eos() -> None:
    tokenizer = MagicMock()
    tokenizer.pad_token_id = None
    tokenizer.eos_token = "</s>"

    with (
        patch("transformer_smasher.internal.load.ensure_downloaded_model"),
        patch(
            "transformer_smasher.internal.load.AutoTokenizer.from_pretrained",
            return_value=tokenizer,
        ),
    ):
        loaded = load_tokenizer(Path("missing"), "unsloth/Llama-3.2-1B-Instruct")

    assert loaded.pad_token == "</s>"


def test_load_tokenizer_existing_pad_token_keeps_it() -> None:
    tokenizer = MagicMock()
    tokenizer.pad_token_id = 0
    tokenizer.pad_token = "<pad>"

    with (
        patch("transformer_smasher.internal.load.ensure_downloaded_model"),
        patch(
            "transformer_smasher.internal.load.AutoTokenizer.from_pretrained",
            return_value=tokenizer,
        ),
    ):
        loaded = load_tokenizer(Path("missing"), "unsloth/Llama-3.2-1B-Instruct")

    assert loaded.pad_token == "<pad>"
