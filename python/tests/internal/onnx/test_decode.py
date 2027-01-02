from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from transformer_smasher.internal.onnx.decode import (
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
    def __init__(
        self,
        token_ids: list[int],
        *,
        smash_type: str = "tensor(float)",
        cache_shape: list[Any] | None = None,
        include_smash: bool = True,
        include_cache: bool = True,
    ) -> None:
        self._token_ids = list(token_ids)
        self._smash_type = smash_type
        self._cache_shape = cache_shape or [
            1,
            NUM_KV_HEADS,
            "past_sequence_length",
            "kv_cache_dim",
        ]
        self._include_smash = include_smash
        self._include_cache = include_cache
        self.feeds: list[dict[str, Any]] = []

    def get_inputs(self) -> list[_Value]:
        values = [
            _Value("input_ids", type="tensor(int64)"),
            _Value("attention_mask", type="tensor(int64)"),
        ]
        if self._include_smash:
            values.extend(
                [
                    _Value("embed_scale", type=self._smash_type),
                    *[
                        _Value(name, type=self._smash_type)
                        for name in PACKED_SMASH_INPUTS
                    ],
                    _Value("final_norm", type=self._smash_type),
                ]
            )
        if self._include_cache:
            for layer in range(NUM_LAYERS):
                values.append(_Value(f"past_key_values.{layer}.key", self._cache_shape))
                values.append(
                    _Value(f"past_key_values.{layer}.value", self._cache_shape)
                )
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
        present = np.zeros((1, NUM_KV_HEADS, total, HEAD_DIM), dtype=np.float32)
        values: list[np.ndarray[Any, Any]] = [logits]
        for _ in range(NUM_LAYERS):
            values.append(present)
            values.append(present)
        return values


def _write_head_dim_config(folder: Path) -> None:
    (folder / "config.json").write_text('{"head_dim": 64}', encoding="utf-8")


def _tokenizer_with_ids(ids: torch.Tensor) -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.return_value = {"input_ids": ids}
    return tokenizer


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


def test_read_eos_ids_non_object_raises(tmp_path: Path) -> None:
    (tmp_path / "generation_config.json").write_text("[]", encoding="utf-8")

    with pytest.raises(TypeError, match="JSON object"):
        read_eos_ids(tmp_path)


def test_session_num_layers_counts_cache_inputs() -> None:
    assert session_num_layers(_Session([])) == NUM_LAYERS


def test_session_num_layers_missing_cache_raises() -> None:
    with pytest.raises(RuntimeError, match="past_key_values"):
        session_num_layers(_Session([], include_cache=False))


def test_smash_numpy_dtype_float_session_returns_float32() -> None:
    assert smash_numpy_dtype(_Session([])) == np.float32


def test_smash_numpy_dtype_float16_session_returns_float16() -> None:
    session = _Session([], smash_type="tensor(float16)")

    assert smash_numpy_dtype(session) == np.float16


def test_smash_numpy_dtype_missing_smash_input_raises() -> None:
    with pytest.raises(RuntimeError, match="attn_scale"):
        smash_numpy_dtype(_Session([], include_smash=False))


def test_greedy_onnx_answer_stops_on_eos_and_feeds_scale(tmp_path: Path) -> None:
    tokenizer = _tokenizer_with_ids(torch.tensor([[1, 2]], dtype=torch.long))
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
    assert session.feeds[1]["input_ids"].tolist() == [[3]]
    tokenizer.decode.assert_called_once_with([3], skip_special_tokens=True)


def test_greedy_onnx_answer_default_feeds_use_healthy_values(tmp_path: Path) -> None:
    tokenizer = _tokenizer_with_ids(torch.tensor([[1, 2]], dtype=torch.long))
    tokenizer.decode.return_value = "ok"
    session = _Session([128009])
    _write_head_dim_config(tmp_path)

    text = greedy_onnx_answer(
        session,
        tokenizer,
        "hi",
        EOS_IDS,
        max_new_tokens=2,
        config_dir=tmp_path,
    )

    assert text == "ok"
    assert session.feeds[0]["attn_scale"].tolist() == [1.0] * NUM_LAYERS


def test_greedy_onnx_answer_stops_at_max_new_tokens(tmp_path: Path) -> None:
    tokenizer = _tokenizer_with_ids(torch.tensor([[1, 2]], dtype=torch.long))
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
    tokenizer.decode.assert_called_once_with([3, 4], skip_special_tokens=True)


def test_greedy_onnx_answer_fixed_head_dim_skips_config() -> None:
    tokenizer = _tokenizer_with_ids(torch.tensor([[1, 2]], dtype=torch.long))
    tokenizer.decode.return_value = "ok"
    session = _Session(
        [128009],
        cache_shape=[1, NUM_KV_HEADS, 0, HEAD_DIM],
    )

    text = greedy_onnx_answer(session, tokenizer, "hi", EOS_IDS, max_new_tokens=1)

    assert text == "ok"


def test_greedy_onnx_answer_symbolic_head_dim_without_config_raises() -> None:
    tokenizer = _tokenizer_with_ids(torch.tensor([[1, 2]], dtype=torch.long))

    with pytest.raises(TypeError, match="symbolic"):
        greedy_onnx_answer(_Session([3]), tokenizer, "hi", EOS_IDS)


def test_greedy_onnx_answer_dynamic_heads_raises(tmp_path: Path) -> None:
    tokenizer = _tokenizer_with_ids(torch.tensor([[1, 2]], dtype=torch.long))
    session = _Session(
        [3],
        cache_shape=[1, "num_heads", 0, HEAD_DIM],
    )
    _write_head_dim_config(tmp_path)

    with pytest.raises(TypeError, match="fixed size"):
        greedy_onnx_answer(
            session,
            tokenizer,
            "hi",
            EOS_IDS,
            config_dir=tmp_path,
        )


def test_encode_prompt_returns_tokenizer_mapping() -> None:
    encoded = {"input_ids": torch.tensor([[1, 2]], dtype=torch.long)}
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.return_value = encoded

    assert encode_prompt(tokenizer, "hi") == encoded


def test_encode_prompt_bad_return_raises() -> None:
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.return_value = [1, 2, 3]

    with pytest.raises(TypeError):
        encode_prompt(tokenizer, "hi")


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
