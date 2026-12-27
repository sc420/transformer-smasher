"""Load the Instruct tokenizer."""

from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from transformer_destroyer.internal.download import ensure_model
from transformer_destroyer.internal.paths import BASE_DIR


def load_tokenizer(model_dir: Path = BASE_DIR) -> PreTrainedTokenizerBase:
    """Load the Instruct tokenizer from the local weight folder."""
    ensure_model(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
