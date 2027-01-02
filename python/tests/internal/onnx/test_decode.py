from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from transformer_smasher.internal.load import load_tokenizer
from transformer_smasher.internal.models import LLAMA_1B
from transformer_smasher.internal.onnx.decode import (
    _argmax_last,
    _empty_past,
    _kv_layout,
    _present_to_past,
    encode_prompt,
    greedy_onnx_answer,
    load_patched_session,
    read_eos_ids,
    read_head_dim,
    session_num_layers,
    smash_numpy_dtype,
)
from transformer_smasher.internal.onnx.feeds import (
    healthy_smash_feeds,
    mute_attn_layer,
)
from transformer_smasher.internal.onnx.patch import PACKED_SMASH_INPUTS
from transformer_smasher.internal.paths import base_dir

NUM_LAYERS = 16
NUM_KV_HEADS = 8
HEAD_DIM = 64
EOS_IDS = frozenset({128001, 128008, 128009})


class _Value:
    def __init__(
        self,
        name: str,
        shape: list[Any] | None = None,
        type: str = "tensor(float)",
    ) -> None:
        self.name = name
        self.shape = shape or []
        self.type = type


class _Session:
    def __init__(self, token_ids: list[int]) -> None:
        self._token_ids = list(token_ids)
        self.feeds: list[dict[str, Any]] = []

    def get_inputs(self) -> list[_Value]:
        values = [
            _Value("input_ids", type="tensor(int64)"),
            _Value("attention_mask", type="tensor(int64)"),
            _Value("embed_scale"),
            *[_Value(name) for name in PACKED_SMASH_INPUTS],
            _Value("final_norm"),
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
    with pytest.raises(FileNotFoundError, match="patch"):
        load_patched_session(tmp_path)


def test_load_patched_session_reads_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "model.onnx").write_bytes(b"onnx")
    (tmp_path / "model.onnx.data").write_bytes(b"data")
    fake = object()
    monkeypatch.setattr(
        "transformer_smasher.internal.onnx.decode.ort.InferenceSession",
        lambda _path, providers: fake,
    )
    assert load_patched_session(tmp_path) is fake


def test_encode_prompt_uses_instruct_markers() -> None:
    tokenizer = load_tokenizer(base_dir(LLAMA_1B), LLAMA_1B.weights)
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


def test_kv_layout_reads_layer_count_and_heads() -> None:
    assert _kv_layout(_Session([]), fallback_head_dim=HEAD_DIM) == (
        NUM_LAYERS,
        NUM_KV_HEADS,
        HEAD_DIM,
    )
    assert session_num_layers(_Session([])) == NUM_LAYERS
    assert smash_numpy_dtype(_Session([])) == np.float32


def test_kv_layout_missing_cache_raises() -> None:
    session = MagicMock()
    session.get_inputs.return_value = [_Value("input_ids")]
    with pytest.raises(RuntimeError, match="past_key_values"):
        _kv_layout(session)


def test_kv_layout_dynamic_heads_raises() -> None:
    session = MagicMock()
    session.get_inputs.return_value = [
        _Value("past_key_values.0.key", [1, "num_heads", 0, HEAD_DIM])
    ]
    with pytest.raises(TypeError, match="fixed size"):
        _kv_layout(session)


def test_kv_layout_symbolic_head_dim_without_fallback_raises() -> None:
    with pytest.raises(TypeError, match="symbolic"):
        _kv_layout(_Session([]))


def test_kv_layout_fixed_head_dim_ignores_fallback() -> None:
    session = MagicMock()
    session.get_inputs.return_value = [
        _Value("past_key_values.0.key", [1, NUM_KV_HEADS, 0, HEAD_DIM])
    ]
    assert _kv_layout(session, fallback_head_dim=32) == (1, NUM_KV_HEADS, HEAD_DIM)


def test_empty_past_starts_with_zero_length() -> None:
    past = _empty_past(NUM_LAYERS, NUM_KV_HEADS, HEAD_DIM)
    assert past["past_key_values.0.key"].shape == (1, NUM_KV_HEADS, 0, HEAD_DIM)
    assert past["past_key_values.15.value"].shape == (1, NUM_KV_HEADS, 0, HEAD_DIM)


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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = torch.tensor([[1, 2]], dtype=torch.long)
    monkeypatch.setattr(
        "transformer_smasher.internal.onnx.decode.encode_prompt",
        lambda _tokenizer, _prompt: {"input_ids": ids},
    )
    tokenizer = MagicMock()
    tokenizer.decode.return_value = " purple"
    session = _Session([3, 128009])
    _write_head_dim_config(tmp_path)

    feeds = mute_attn_layer(healthy_smash_feeds(NUM_LAYERS), 0)
    text = greedy_onnx_answer(
        session,
        tokenizer,
        "hi",
        EOS_IDS,
        feeds,
        max_new_tokens=4,
        config_dir=tmp_path,
    )

    assert text == "purple"
    assert len(session.feeds) == 2
    assert session.feeds[0]["attn_scale"].tolist()[0] == 0.0
    assert session.feeds[0]["attn_scale"].shape == (NUM_LAYERS,)
    assert float(session.feeds[0]["embed_scale"]) == 1.0
    assert float(session.feeds[0]["final_norm"]) == 1.0
    assert session.feeds[1]["input_ids"].tolist() == [[3]]
    assert session.feeds[1]["past_key_values.0.key"].shape[2] == 2
    tokenizer.decode.assert_called_once_with([3], skip_special_tokens=True)


def test_greedy_onnx_answer_stops_at_max_new_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = torch.tensor([[1, 2]], dtype=torch.long)
    monkeypatch.setattr(
        "transformer_smasher.internal.onnx.decode.encode_prompt",
        lambda _tokenizer, _prompt: {"input_ids": ids},
    )
    tokenizer = MagicMock()
    tokenizer.decode.return_value = "ab"
    session = _Session([3, 4, 5])
    _write_head_dim_config(tmp_path)

    text = greedy_onnx_answer(
        session,
        tokenizer,
        "hi",
        EOS_IDS,
        max_new_tokens=2,
        config_dir=tmp_path,
    )

    assert text == "ab"
    assert len(session.feeds) == 2
    tokenizer.decode.assert_called_once_with([3, 4], skip_special_tokens=True)


def test_read_head_dim_explicit_value_returns_it(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"head_dim": 64}', encoding="utf-8")
    assert read_head_dim(tmp_path) == 64


def test_read_head_dim_missing_field_divides_hidden_size(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        '{"hidden_size": 960, "num_attention_heads": 15}',
        encoding="utf-8",
    )
    assert read_head_dim(tmp_path) == 64


def test_read_head_dim_missing_fields_raises(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="head_dim"):
        read_head_dim(tmp_path)


def test_read_head_dim_indivisible_hidden_size_raises(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        '{"hidden_size": 10, "num_attention_heads": 3}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="divide"):
        read_head_dim(tmp_path)


def test_read_head_dim_non_object_raises(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("[]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        read_head_dim(tmp_path)


def test_read_eos_ids_list_returns_ids(tmp_path: Path) -> None:
    (tmp_path / "generation_config.json").write_text(
        '{"eos_token_id": [128001, 128009]}',
        encoding="utf-8",
    )

    assert read_eos_ids(tmp_path) == frozenset({128001, 128009})


def test_read_eos_ids_single_id_returns_set(tmp_path: Path) -> None:
    (tmp_path / "generation_config.json").write_text(
        '{"eos_token_id": 151645}',
        encoding="utf-8",
    )

    assert read_eos_ids(tmp_path) == frozenset({151645})


def test_read_eos_ids_missing_key_raises(tmp_path: Path) -> None:
    (tmp_path / "generation_config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="eos_token_id"):
        read_eos_ids(tmp_path)


def _write_head_dim_config(folder: Path) -> None:
    (folder / "config.json").write_text('{"head_dim": 64}', encoding="utf-8")
