from unittest.mock import MagicMock

import pytest

from transformer_destroyer.internal.decode import encode_prompt
from transformer_destroyer.internal.load import load_tokenizer


def test_encode_prompt_uses_instruct_markers() -> None:
    tokenizer = load_tokenizer()
    encoded = encode_prompt(tokenizer, "What does 1 + 1 equal?")
    ids = encoded["input_ids"][0].tolist()
    text = tokenizer.decode(ids, skip_special_tokens=False)
    assert isinstance(text, str)
    assert "<|start_header_id|>user<|end_header_id|>" in text
    assert "What does 1 + 1 equal?" in text
    assert text.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")


def test_encode_prompt_bad_return_raises() -> None:
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.return_value = [1, 2, 3]
    with pytest.raises(TypeError):
        encode_prompt(tokenizer, "hi")
