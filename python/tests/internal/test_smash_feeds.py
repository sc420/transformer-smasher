"""Tests for healthy and muted smash feeds."""

import numpy as np
import pytest

from transformer_smasher.internal.smash_feeds import (
    healthy_smash_feeds,
    mute_attn_layer,
)


def test_healthy_smash_feeds_three_layers_returns_rest_values() -> None:
    feeds = healthy_smash_feeds(3)

    assert float(feeds["embed_scale"]) == 1.0
    assert feeds["attn_scale"].tolist() == [1.0, 1.0, 1.0]
    assert feeds["attn_norm"].tolist() == [1.0, 1.0, 1.0]
    assert feeds["mlp_scale"].tolist() == [1.0, 1.0, 1.0]
    assert feeds["mlp_norm"].tolist() == [1.0, 1.0, 1.0]
    assert feeds["wire_attn_disconnect"].tolist() == [0.0, 0.0, 0.0]
    assert feeds["wire_mlp_disconnect"].tolist() == [0.0, 0.0, 0.0]
    assert float(feeds["final_norm"]) == 1.0
    assert feeds["attn_scale"].dtype == np.float32


def test_healthy_smash_feeds_float16_dtype_returns_float16() -> None:
    feeds = healthy_smash_feeds(2, dtype=np.float16)

    assert feeds["embed_scale"].dtype == np.float16
    assert feeds["attn_scale"].dtype == np.float16
    assert feeds["final_norm"].dtype == np.float16


def test_mute_attn_layer_middle_layer_zeros_one_scale() -> None:
    healthy = healthy_smash_feeds(3)

    smashed = mute_attn_layer(healthy, 1)

    assert smashed["attn_scale"].tolist() == [1.0, 0.0, 1.0]
    assert healthy["attn_scale"].tolist() == [1.0, 1.0, 1.0]
    assert smashed["mlp_scale"].tolist() == [1.0, 1.0, 1.0]


def test_mute_attn_layer_out_of_range_raises() -> None:
    feeds = healthy_smash_feeds(2)

    with pytest.raises(IndexError):
        mute_attn_layer(feeds, 2)
