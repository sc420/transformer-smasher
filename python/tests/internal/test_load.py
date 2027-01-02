from pathlib import Path
from unittest.mock import MagicMock, patch

from transformer_smasher.internal.load import load_tokenizer


def test_load_tokenizer_sets_pad_token() -> None:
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
