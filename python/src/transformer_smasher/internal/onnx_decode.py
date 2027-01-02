"""Greedy decode for the patched ONNX model."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import onnxruntime as ort  # type: ignore[import-untyped]
import torch
from transformers import PreTrainedTokenizerBase

from transformer_smasher.internal.constants import MAX_NEW_TOKENS
from transformer_smasher.internal.onnx_patch import PACKED_SMASH_INPUTS
from transformer_smasher.internal.smash_feeds import healthy_smash_feeds

PastCache = dict[str, npt.NDArray[np.float32]]


class OnnxSession(Protocol):
    """Minimal session surface used by greedy decode."""

    def get_inputs(self) -> Sequence[Any]:
        """Return graph inputs in session order."""

    def get_outputs(self) -> Sequence[Any]:
        """Return graph outputs in session order."""

    def run(
        self, output_names: Sequence[str] | None, feeds: Mapping[str, Any]
    ) -> Sequence[Any]:
        """Run one forward pass."""


def load_patched_session(model_dir: Path) -> ort.InferenceSession:
    """Load the patched WebGPU ONNX that patch writes."""
    model_path = model_dir / "model.onnx"
    data_path = model_dir / "model.onnx.data"
    if not model_path.exists() or not data_path.exists():
        raise FileNotFoundError(
            f"Patched ONNX is missing in {model_dir}. Run uv run patch first."
        )
    return ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])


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


def greedy_onnx_answer(
    session: OnnxSession,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    eos_ids: frozenset[int],
    smash_feeds: Mapping[str, Any] | None = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
    config_dir: Path | None = None,
) -> str:
    """Generate a greedy answer from the patched ONNX and return only the new text."""
    encoded = encode_prompt(tokenizer, prompt)
    ids = encoded["input_ids"].detach().cpu().numpy().astype(np.int64)
    fallback_head_dim = None if config_dir is None else read_head_dim(config_dir)
    num_layers, num_kv_heads, head_dim = _kv_layout(
        session, fallback_head_dim=fallback_head_dim
    )
    packed = (
        dict(smash_feeds)
        if smash_feeds is not None
        else healthy_smash_feeds(num_layers, _smash_numpy_dtype(session))
    )
    past = _empty_past(num_layers, num_kv_heads, head_dim)
    generated: list[int] = []
    output_names = [item.name for item in session.get_outputs()]

    for _ in range(max_new_tokens):
        past_len = int(past["past_key_values.0.key"].shape[2])
        total = past_len + int(ids.shape[1])
        feeds: dict[str, Any] = {
            "input_ids": ids,
            "attention_mask": np.ones((1, total), dtype=np.int64),
            **packed,
            **past,
        }
        named = dict(zip(output_names, session.run(output_names, feeds), strict=True))
        next_id = _argmax_last(named["logits"])
        past = _present_to_past(named, num_layers)
        if next_id in eos_ids:
            break
        generated.append(next_id)
        ids = np.array([[next_id]], dtype=np.int64)

    text = tokenizer.decode(generated, skip_special_tokens=True)
    return str(text).strip()


def session_num_layers(session: OnnxSession) -> int:
    """Return the KV-cache layer count from the session inputs."""
    return len(_past_keys(session))


def read_head_dim(model_dir: Path) -> int:
    """Return head dim from config.json, or hidden_size divided by head count."""
    path = model_dir / "config.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("config.json must be a JSON object.")
    value = payload.get("head_dim")
    if isinstance(value, int):
        return value
    hidden = payload.get("hidden_size")
    heads = payload.get("num_attention_heads")
    if not isinstance(hidden, int) or not isinstance(heads, int) or heads == 0:
        raise ValueError("config.json is missing head_dim.")
    if hidden % heads != 0:
        raise ValueError("hidden_size must divide by num_attention_heads.")
    return hidden // heads


def read_eos_ids(model_dir: Path) -> frozenset[int]:
    """Return EOS ids from generation_config.json."""
    path = model_dir / "generation_config.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("generation_config.json must be a JSON object.")
    value = payload.get("eos_token_id")
    if isinstance(value, int):
        return frozenset({value})
    if (
        isinstance(value, list)
        and value
        and all(isinstance(item, int) for item in value)
    ):
        return frozenset(value)
    raise ValueError("generation_config.json is missing eos_token_id.")


def smash_numpy_dtype(session: OnnxSession) -> npt.DTypeLike:
    """Return the numpy dtype that matches the packed smash inputs."""
    return _smash_numpy_dtype(session)


def _smash_numpy_dtype(session: OnnxSession) -> npt.DTypeLike:
    for item in session.get_inputs():
        if item.name == PACKED_SMASH_INPUTS[0]:
            type_name = str(getattr(item, "type", "tensor(float)"))
            if "float16" in type_name:
                return np.float16
            return np.float32
    raise RuntimeError("ONNX is missing attn_scale.")


def _past_keys(session: OnnxSession) -> list[Any]:
    keys = [
        item
        for item in session.get_inputs()
        if item.name.startswith("past_key_values.") and item.name.endswith(".key")
    ]
    if not keys:
        raise RuntimeError("ONNX is missing past_key_values inputs.")
    return keys


def _kv_layout(
    session: OnnxSession, *, fallback_head_dim: int | None = None
) -> tuple[int, int, int]:
    keys = _past_keys(session)
    heads = keys[0].shape[1]
    raw_head_dim = keys[0].shape[3]
    if not isinstance(heads, int):
        raise TypeError("ONNX past_key_values heads are not a fixed size.")
    if isinstance(raw_head_dim, int):
        return len(keys), heads, raw_head_dim
    if fallback_head_dim is None:
        raise TypeError(
            "ONNX past_key_values head dim is symbolic. Read head_dim from config.json."
        )
    return len(keys), heads, fallback_head_dim


def _empty_past(num_layers: int, num_kv_heads: int, head_dim: int) -> PastCache:
    empty = np.zeros((1, num_kv_heads, 0, head_dim), dtype=np.float32)
    past: PastCache = {}
    for layer in range(num_layers):
        past[f"past_key_values.{layer}.key"] = empty
        past[f"past_key_values.{layer}.value"] = empty
    return past


def _present_to_past(outputs: dict[str, Any], num_layers: int) -> PastCache:
    past: PastCache = {}
    for layer in range(num_layers):
        past[f"past_key_values.{layer}.key"] = np.asarray(
            outputs[f"present.{layer}.key"], dtype=np.float32
        )
        past[f"past_key_values.{layer}.value"] = np.asarray(
            outputs[f"present.{layer}.value"], dtype=np.float32
        )
    return past


def _argmax_last(logits: npt.NDArray[np.floating[Any]]) -> int:
    return int(np.argmax(logits[0, -1]))
