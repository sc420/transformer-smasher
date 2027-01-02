"""Load the Instruct tokenizer."""

from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from transformer_smasher.internal.hf.download import ensure_downloaded_model


def load_tokenizer(model_dir: Path, repo_id: str) -> PreTrainedTokenizerBase:
    """Load the Instruct tokenizer from the local weight folder."""
    ensure_downloaded_model(repo_id, model_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
