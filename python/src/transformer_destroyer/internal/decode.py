"""Wrap a user question in the Instruct chat format."""

from collections.abc import Mapping

import torch
from transformers import PreTrainedTokenizerBase


def encode_prompt(
    tokenizer: PreTrainedTokenizerBase, prompt: str
) -> dict[str, torch.Tensor]:
    """Wrap a user question in the Instruct chat format and tokenize it."""
    messages = [{"role": "user", "content": prompt}]
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
    )
    if not isinstance(encoded, Mapping):
        raise TypeError("Tokenizer did not return a mapping of tensors.")
    return dict(encoded)
