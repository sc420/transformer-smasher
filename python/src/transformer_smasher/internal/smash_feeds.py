"""Pack healthy and smashed ONNX smash feeds."""

from typing import Final

import numpy as np
import numpy.typing as npt

from transformer_smasher.internal.onnx_patch import (
    EMBED_SCALE_INPUT,
    FINAL_NORM_INPUT,
    PACKED_SMASH_INPUTS,
)

_HEALTHY_PACKED: Final[dict[str, float]] = {
    "attn_scale": 1.0,
    "attn_norm": 1.0,
    "mlp_scale": 1.0,
    "mlp_norm": 1.0,
    "wire_attn_disconnect": 0.0,
    "wire_mlp_disconnect": 0.0,
}


def healthy_smash_feeds(
    num_layers: int,
    dtype: npt.DTypeLike = np.float32,
) -> dict[str, npt.NDArray[np.floating]]:
    """Return rest values for every smash graph input."""
    feeds: dict[str, npt.NDArray[np.floating]] = {
        EMBED_SCALE_INPUT: np.array(1.0, dtype=dtype),
    }
    for name in PACKED_SMASH_INPUTS:
        feeds[name] = np.full((num_layers,), _HEALTHY_PACKED[name], dtype=dtype)
    feeds[FINAL_NORM_INPUT] = np.array(1.0, dtype=dtype)
    return feeds


def mute_attn_layer(
    feeds: dict[str, npt.NDArray[np.floating]],
    layer: int,
) -> dict[str, npt.NDArray[np.floating]]:
    """Return a copy of feeds with one attention write muted."""
    smashed = {name: np.array(value, copy=True) for name, value in feeds.items()}
    smashed["attn_scale"][layer] = 0.0
    return smashed
