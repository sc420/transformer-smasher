from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from transformer_destroyer.internal.onnx_decode import (
    _argmax_last,
    _empty_past,
    _kv_layout,
    _present_to_past,
    greedy_onnx_answer,
    load_patched_session,
)

NUM_LAYERS = 16
NUM_KV_HEADS = 8


class _Value:
    def __init__(self, name: str, shape: list[Any] | None = None) -> None:
        self.name = name
        self.shape = shape or []


class _Session:
    def __init__(self, token_ids: list[int]) -> None:
        self._token_ids = list(token_ids)
        self.feeds: list[dict[str, Any]] = []

    def get_inputs(self) -> list[_Value]:
        values = [
            _Value("input_ids"),
            _Value("attention_mask"),
            _Value("attn_scale"),
        ]
        for layer in range(NUM_LAYERS):
            shape = [1, NUM_KV_HEADS, "past_sequence_length", "kv_cache_dim"]
            values.append(_Value(f"past_key_values.{layer}.key", shape))
            values.append(_Value(f"past_key_values.{layer}.value", shape))
        return values

    def get_outputs(self) -> list[_Value]:
        names = ["logits"]
        for layer in range(NUM_LAYERS):
            names.append(f"present.{layer}.key")
            names.append(f"present.{layer}.value")
        return [_Value(name) for name in names]

    def run(
        self, output_names: Sequence[str] | None, feeds: Mapping[str, Any]
    ) -> Sequence[Any]:
        del output_names
        self.feeds.append(dict(feeds))
        token_id = self._token_ids.pop(0)
        logits = np.zeros((1, feeds["input_ids"].shape[1], 128256), dtype=np.float32)
        logits[0, -1, token_id] = 1.0
        past_len = int(feeds["past_key_values.0.key"].shape[2])
        total = past_len + int(feeds["input_ids"].shape[1])
        present = np.zeros((1, NUM_KV_HEADS, total, 64), dtype=np.float32)
        values: list[np.ndarray[Any, Any]] = [logits]
        for _ in range(NUM_LAYERS):
            values.append(present)
            values.append(present)
        return values


def test_load_patched_session_missing_files_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="export-onnx"):
        load_patched_session(tmp_path)


def test_load_patched_session_reads_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "model.onnx").write_bytes(b"onnx")
    (tmp_path / "model.onnx.data").write_bytes(b"data")
    fake = object()
    monkeypatch.setattr(
        "transformer_destroyer.internal.onnx_decode.ort.InferenceSession",
        lambda _path, providers: fake,
    )
    assert load_patched_session(tmp_path) is fake


def test_kv_layout_reads_layer_count_and_heads() -> None:
    assert _kv_layout(_Session([])) == (NUM_LAYERS, NUM_KV_HEADS)


def test_kv_layout_missing_cache_raises() -> None:
    session = MagicMock()
    session.get_inputs.return_value = [_Value("input_ids")]
    with pytest.raises(RuntimeError, match="past_key_values"):
        _kv_layout(session)


def test_kv_layout_dynamic_heads_raises() -> None:
    session = MagicMock()
    session.get_inputs.return_value = [
        _Value("past_key_values.0.key", [1, "num_heads", 0, 64])
    ]
    with pytest.raises(TypeError, match="fixed size"):
        _kv_layout(session)


def test_empty_past_starts_with_zero_length() -> None:
    past = _empty_past(NUM_LAYERS, NUM_KV_HEADS)
    assert past["past_key_values.0.key"].shape == (1, NUM_KV_HEADS, 0, 64)
    assert past["past_key_values.15.value"].shape == (1, NUM_KV_HEADS, 0, 64)


def test_present_to_past_renames_cache_tensors() -> None:
    outputs: dict[str, Any] = {}
    for layer in range(NUM_LAYERS):
        outputs[f"present.{layer}.key"] = np.ones(
            (1, NUM_KV_HEADS, 2, 64), dtype=np.float32
        )
        outputs[f"present.{layer}.value"] = np.zeros(
            (1, NUM_KV_HEADS, 2, 64), dtype=np.float32
        )
    past = _present_to_past(outputs, NUM_LAYERS)
    assert past["past_key_values.3.key"].shape[2] == 2
    assert float(past["past_key_values.3.key"][0, 0, 0, 0]) == 1.0


def test_argmax_last_picks_top_logit() -> None:
    logits = np.array([[[0.1, 0.9, 0.2], [0.0, 0.1, 0.8]]], dtype=np.float32)
    assert _argmax_last(logits) == 2


def test_greedy_onnx_answer_stops_on_eos_and_feeds_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = torch.tensor([[1, 2]], dtype=torch.long)
    monkeypatch.setattr(
        "transformer_destroyer.internal.onnx_decode.encode_prompt",
        lambda _tokenizer, _prompt: {"input_ids": ids},
    )
    tokenizer = MagicMock()
    tokenizer.decode.return_value = " purple"
    session = _Session([3, 128009])

    text = greedy_onnx_answer(session, tokenizer, "hi", 0.0, max_new_tokens=4)

    assert text == "purple"
    assert len(session.feeds) == 2
    assert float(session.feeds[0]["attn_scale"]) == 0.0
    assert session.feeds[1]["input_ids"].tolist() == [[3]]
    assert session.feeds[1]["past_key_values.0.key"].shape[2] == 2
    tokenizer.decode.assert_called_once_with([3], skip_special_tokens=True)


def test_greedy_onnx_answer_stops_at_max_new_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = torch.tensor([[1, 2]], dtype=torch.long)
    monkeypatch.setattr(
        "transformer_destroyer.internal.onnx_decode.encode_prompt",
        lambda _tokenizer, _prompt: {"input_ids": ids},
    )
    tokenizer = MagicMock()
    tokenizer.decode.return_value = "ab"
    session = _Session([3, 4, 5])

    text = greedy_onnx_answer(session, tokenizer, "hi", 1.0, max_new_tokens=2)

    assert text == "ab"
    assert len(session.feeds) == 2
    tokenizer.decode.assert_called_once_with([3, 4], skip_special_tokens=True)
