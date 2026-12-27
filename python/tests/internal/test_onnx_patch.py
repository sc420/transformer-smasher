from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from transformer_destroyer.internal.onnx_patch import (
    ATTN_SCALE_INPUT,
    insert_attn_scale,
)


def _tiny_graph(path: Path, dtype: int) -> None:
    attn_name = "/model/layers.0/attn/o_proj/MatMul/output_0"
    attn = helper.make_tensor_value_info(attn_name, dtype, [1])
    skip = helper.make_node(
        "Add",
        ["residual", attn_name],
        ["sum"],
        name="/model/layers.0/post_attention_layernorm/SkipLayerNorm",
    )
    past = helper.make_tensor_value_info("past_key_values.0.key", dtype, [1])
    graph = helper.make_graph(
        [skip],
        "tiny",
        [past, helper.make_tensor_value_info("residual", dtype, [1]), attn],
        [helper.make_tensor_value_info("sum", dtype, [1])],
    )
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)]), path
    )


def test_insert_attn_scale_rewires_skip_and_matches_dtype(tmp_path: Path) -> None:
    src = tmp_path / "model.onnx"
    dst = tmp_path / "patched.onnx"
    _tiny_graph(src, TensorProto.FLOAT)
    insert_attn_scale(src, dst, layer_index=0)
    model = onnx.load(dst)
    names = [item.name for item in model.graph.input]
    assert ATTN_SCALE_INPUT in names
    scale = next(item for item in model.graph.input if item.name == ATTN_SCALE_INPUT)
    assert scale.type.tensor_type.elem_type == TensorProto.FLOAT
    skip = next(
        node
        for node in model.graph.node
        if node.name.endswith("post_attention_layernorm/SkipLayerNorm")
    )
    assert skip.input[1].endswith("attn_scale/output_0")


def test_insert_attn_scale_missing_cache_raises(tmp_path: Path) -> None:
    graph = helper.make_graph([], "empty", [], [])
    src = tmp_path / "empty.onnx"
    onnx.save(helper.make_model(graph), src)
    with pytest.raises(RuntimeError, match="past_key_values"):
        insert_attn_scale(src, tmp_path / "out.onnx", layer_index=0)


def test_insert_attn_scale_missing_skip_raises(tmp_path: Path) -> None:
    graph = helper.make_graph(
        [],
        "empty",
        [
            helper.make_tensor_value_info(
                "past_key_values.0.key", TensorProto.FLOAT, [1]
            )
        ],
        [],
    )
    src = tmp_path / "empty.onnx"
    onnx.save(helper.make_model(graph), src)
    with pytest.raises(RuntimeError):
        insert_attn_scale(src, tmp_path / "out.onnx", layer_index=0)


def test_insert_attn_scale_wrong_input_raises(tmp_path: Path) -> None:
    skip = helper.make_node(
        "Add",
        ["a", "b"],
        ["c"],
        name="/model/layers.0/post_attention_layernorm/SkipLayerNorm",
    )
    graph = helper.make_graph(
        [skip],
        "bad",
        [
            helper.make_tensor_value_info(
                "past_key_values.0.key", TensorProto.FLOAT, [1]
            ),
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [1]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [1]),
        ],
        [helper.make_tensor_value_info("c", TensorProto.FLOAT, [1])],
    )
    src = tmp_path / "bad.onnx"
    onnx.save(helper.make_model(graph), src)
    with pytest.raises(RuntimeError):
        insert_attn_scale(src, tmp_path / "out.onnx", layer_index=0)
