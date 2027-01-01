"""Tests for packed smash-feed insertion."""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import onnx
import pytest
from onnx import TensorProto, helper

from transformer_smasher.internal.onnx_patch import (
    EMBED_SCALE_INPUT,
    FINAL_NORM_INPUT,
    PACKED_SMASH_INPUTS,
    SMASH_INPUTS,
    _apply_rewires,
    _smash_dtype,
    insert_smash_feeds,
)


def _skip_node(
    *,
    name: str,
    residual: str,
    block: str,
    weight: str,
    output_0: str,
    output_3: str | None,
    swap_inputs: bool = False,
) -> onnx.NodeProto:
    inputs = [block, residual, weight] if swap_inputs else [residual, block, weight]
    outputs = [output_0]
    if output_3 is not None:
        outputs = [output_0, "", "", output_3]
    return helper.make_node(
        "SkipSimplifiedLayerNormalization",
        inputs,
        outputs,
        name=name,
        domain="com.microsoft",
    )


def _fused_graph(
    path: Path,
    *,
    dtype: int = TensorProto.FLOAT,
    layers: int = 2,
    swap_attn_skip: bool = False,
    attn_block: str | None = None,
) -> None:
    residual = "residual"
    nodes: list[onnx.NodeProto] = [
        helper.make_node(
            "Gather",
            ["embed.weight", "input_ids"],
            [residual],
            name="/model/embed_tokens/Gather",
        ),
        helper.make_node(
            "Identity",
            [residual],
            ["embed_copy"],
            name="/model/embed_copy",
        ),
        helper.make_node(
            "SimplifiedLayerNormalization",
            [residual, "norm0.weight"],
            ["/model/layers.0/input_layernorm/output_0"],
            name="/model/layers.0/input_layernorm/LayerNorm",
            domain="com.microsoft",
        ),
    ]
    nodes.append(
        helper.make_node(
            "Identity",
            ["/model/layers.0/input_layernorm/output_0"],
            ["/model/layers.0/attn/qkv/output_0"],
            name="/model/layers.0/attn/qkv",
        )
    )
    previous_sum = residual
    for layer in range(layers):
        attn_out = f"/model/layers.{layer}/attn/o_proj/MatMul/output_0"
        nodes.append(
            helper.make_node(
                "Identity",
                [f"/model/layers.{layer}/attn/qkv/output_0"]
                if layer == 0
                else [f"/model/layers.{layer}/input_layernorm/output_0"],
                [attn_out],
                name=f"/model/layers.{layer}/attn/o_proj/MatMul_Q4",
            )
        )
        skip_block = attn_block if layer == 0 and attn_block is not None else attn_out
        post_0 = f"/model/layers.{layer}/post_attention_layernorm/output_0"
        post_3 = f"/model/layers.{layer}/post_attention_layernorm/output_3"
        nodes.append(
            _skip_node(
                name=f"/model/layers.{layer}/post_attention_layernorm/SkipLayerNorm",
                residual=(
                    previous_sum
                    if layer == 0
                    else f"/model/layers.{layer}/input_layernorm/output_3"
                ),
                block=skip_block,
                weight=f"post{layer}.weight",
                output_0=post_0,
                output_3=post_3,
                swap_inputs=swap_attn_skip and layer == 0,
            )
        )
        nodes.append(
            helper.make_node(
                "Identity",
                [post_0],
                [f"/model/layers.{layer}/mlp/gate/output_0"],
                name=f"/model/layers.{layer}/mlp/gate",
            )
        )
        mlp_out = f"/model/layers.{layer}/mlp/down_proj/MatMul/output_0"
        nodes.append(
            helper.make_node(
                "Identity",
                [f"/model/layers.{layer}/mlp/gate/output_0"],
                [mlp_out],
                name=f"/model/layers.{layer}/mlp/down_proj/MatMul_Q4",
            )
        )
        if layer + 1 < layers:
            next_0 = f"/model/layers.{layer + 1}/input_layernorm/output_0"
            next_3 = f"/model/layers.{layer + 1}/input_layernorm/output_3"
            nodes.append(
                _skip_node(
                    name=f"/model/layers.{layer + 1}/input_layernorm/SkipLayerNorm",
                    residual=post_3,
                    block=mlp_out,
                    weight=f"in{layer + 1}.weight",
                    output_0=next_0,
                    output_3=next_3,
                )
            )
            nodes.append(
                helper.make_node(
                    "Identity",
                    [next_0],
                    [f"/model/layers.{layer + 1}/attn/qkv/output_0"],
                    name=f"/model/layers.{layer + 1}/attn/qkv",
                )
            )
            previous_sum = next_3
        else:
            final_0 = f"/model/layers.{layers}/final_norm_layernorm/output_0"
            nodes.append(
                _skip_node(
                    name=f"/model/layers.{layers}/final_norm_layernorm/SkipLayerNorm",
                    residual=post_3,
                    block=mlp_out,
                    weight="final.weight",
                    output_0=final_0,
                    output_3=None,
                )
            )
            nodes.append(
                helper.make_node(
                    "Identity",
                    [final_0],
                    ["logits"],
                    name="/lm_head/MatMul_Q4",
                )
            )

    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1]),
        helper.make_tensor_value_info("embed.weight", dtype, [1]),
        helper.make_tensor_value_info("norm0.weight", dtype, [1]),
    ]
    for layer in range(layers):
        inputs.append(
            helper.make_tensor_value_info(f"past_key_values.{layer}.key", dtype, [1])
        )
        inputs.append(helper.make_tensor_value_info(f"post{layer}.weight", dtype, [1]))
        if layer > 0:
            inputs.append(
                helper.make_tensor_value_info(f"in{layer}.weight", dtype, [1])
            )
    inputs.append(helper.make_tensor_value_info("final.weight", dtype, [1]))
    graph = helper.make_graph(
        nodes,
        "fused",
        inputs,
        [
            helper.make_tensor_value_info("logits", dtype, [1]),
            helper.make_tensor_value_info("embed_copy", dtype, [1]),
        ],
    )
    onnx.save(
        helper.make_model(
            graph,
            opset_imports=[
                helper.make_opsetid("", 18),
                helper.make_opsetid("com.microsoft", 1),
            ],
        ),
        path,
    )


def _rewrite(path: Path, mutate: Callable[[onnx.ModelProto], None]) -> None:
    model = onnx.load(path)
    mutate(model)
    onnx.save(model, path)


def _node(model: onnx.ModelProto, name: str) -> onnx.NodeProto:
    node = next(item for item in model.graph.node if item.name == name)
    return cast(onnx.NodeProto, node)


def test_insert_smash_feeds_float_graph_adds_packed_inputs(tmp_path: Path) -> None:
    src = tmp_path / "model.onnx"
    dst = tmp_path / "patched.onnx"
    _fused_graph(src, dtype=TensorProto.FLOAT)

    insert_smash_feeds(src=src, dst=dst)

    model = onnx.load(dst)
    smash_names = [item.name for item in model.graph.input if item.name in SMASH_INPUTS]
    assert smash_names == list(SMASH_INPUTS)
    inputs = {item.name: item for item in model.graph.input}
    assert EMBED_SCALE_INPUT in inputs
    assert inputs[EMBED_SCALE_INPUT].type.tensor_type.elem_type == TensorProto.FLOAT
    assert list(inputs[EMBED_SCALE_INPUT].type.tensor_type.shape.dim) == []
    for name in PACKED_SMASH_INPUTS:
        assert name in inputs
        assert inputs[name].type.tensor_type.elem_type == TensorProto.FLOAT
        dims = inputs[name].type.tensor_type.shape.dim
        assert len(dims) == 1
        assert dims[0].dim_value == 2
    assert FINAL_NORM_INPUT in inputs
    assert inputs[FINAL_NORM_INPUT].type.tensor_type.elem_type == TensorProto.FLOAT
    assert list(inputs[FINAL_NORM_INPUT].type.tensor_type.shape.dim) == []


def test_insert_smash_feeds_embed_scale_rewires_lookup_consumers(
    tmp_path: Path,
) -> None:
    src = tmp_path / "model.onnx"
    dst = tmp_path / "patched.onnx"
    _fused_graph(src)

    insert_smash_feeds(src=src, dst=dst)

    model = onnx.load(dst)
    scaled = "/model/embed_tokens/embed_scale/output_0"
    scale = _node(model, "/model/embed_tokens/embed_scale")
    assert list(scale.input) == ["residual", EMBED_SCALE_INPUT]
    assert _node(model, "/model/embed_copy").input[0] == scaled
    assert _node(model, "/model/layers.0/input_layernorm/LayerNorm").input[0] == scaled
    assert _node(model, "/model/layers.0/wire_attn").input[0] == scaled
    assert _node(model, "/model/layers.0/attn_norm/raw").input[0] == scaled


def test_insert_smash_feeds_default_skip_slots_rewire_by_producer(
    tmp_path: Path,
) -> None:
    src = tmp_path / "model.onnx"
    dst = tmp_path / "patched.onnx"
    _fused_graph(src)

    insert_smash_feeds(src=src, dst=dst)

    skip = _node(
        onnx.load(dst),
        "/model/layers.0/post_attention_layernorm/SkipLayerNorm",
    )
    assert skip.input[0] == "/model/layers.0/wire_attn/output_0"
    assert skip.input[1] == "/model/layers.0/attn/o_proj/attn_scale/output_0"


def test_insert_smash_feeds_swapped_skip_inputs_still_match_producer(
    tmp_path: Path,
) -> None:
    src = tmp_path / "model.onnx"
    dst = tmp_path / "patched.onnx"
    _fused_graph(src, swap_attn_skip=True)

    insert_smash_feeds(src=src, dst=dst)

    skip = _node(
        onnx.load(dst),
        "/model/layers.0/post_attention_layernorm/SkipLayerNorm",
    )
    assert skip.input[0] == "/model/layers.0/attn/o_proj/attn_scale/output_0"
    assert skip.input[1] == "/model/layers.0/wire_attn/output_0"


def test_insert_smash_feeds_final_norm_keeps_sum_and_rewires_head(
    tmp_path: Path,
) -> None:
    src = tmp_path / "model.onnx"
    dst = tmp_path / "patched.onnx"
    _fused_graph(src)

    insert_smash_feeds(src=src, dst=dst)

    model = onnx.load(dst)
    final = _node(model, "/model/layers.2/final_norm_layernorm/SkipLayerNorm")
    assert final.output[3].endswith("output_3")
    assert _node(model, "/lm_head/MatMul_Q4").input[0] == "/model/final_norm/output_0"
    assert (
        _node(model, "/model/layers.0/mlp/gate").input[0]
        == "/model/layers.0/mlp_norm/output_0"
    )
    assert (
        _node(model, "/model/layers.1/attn/qkv").input[0]
        == "/model/layers.1/attn_norm/output_0"
    )


def test_insert_smash_feeds_missing_cache_raises(tmp_path: Path) -> None:
    src = tmp_path / "empty.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "empty", [], [])), src)

    with pytest.raises(RuntimeError, match="past_key_values"):
        insert_smash_feeds(src=src, dst=tmp_path / "out.onnx")


def test_insert_smash_feeds_missing_embedding_producer_raises(tmp_path: Path) -> None:
    src = tmp_path / "model.onnx"
    _fused_graph(src)

    def drop_embed(model: onnx.ModelProto) -> None:
        kept = [
            node
            for node in model.graph.node
            if node.name != "/model/embed_tokens/Gather"
        ]
        del model.graph.node[:]
        model.graph.node.extend(kept)
        model.graph.input.append(
            helper.make_tensor_value_info("residual", TensorProto.FLOAT, [1])
        )

    _rewrite(src, drop_embed)

    with pytest.raises(RuntimeError, match="Missing embedding producer"):
        insert_smash_feeds(src=src, dst=tmp_path / "out.onnx")


def test_insert_smash_feeds_missing_skip_raises(tmp_path: Path) -> None:
    src = tmp_path / "model.onnx"
    _fused_graph(src)

    def drop_skip(model: onnx.ModelProto) -> None:
        kept = [
            node
            for node in model.graph.node
            if node.name != "/model/layers.0/post_attention_layernorm/SkipLayerNorm"
        ]
        del model.graph.node[:]
        model.graph.node.extend(kept)

    _rewrite(src, drop_skip)

    with pytest.raises(RuntimeError, match="Missing"):
        insert_smash_feeds(src=src, dst=tmp_path / "out.onnx")


def test_insert_smash_feeds_unmatched_skip_input_raises(tmp_path: Path) -> None:
    src = tmp_path / "model.onnx"
    _fused_graph(src, attn_block="not_attn")

    with pytest.raises(RuntimeError, match="does not read"):
        insert_smash_feeds(src=src, dst=tmp_path / "out.onnx")


def test_insert_smash_feeds_existing_inputs_raises(tmp_path: Path) -> None:
    src = tmp_path / "model.onnx"
    dst = tmp_path / "patched.onnx"
    _fused_graph(src)
    insert_smash_feeds(src=src, dst=dst)

    with pytest.raises(RuntimeError, match="already has smash inputs"):
        insert_smash_feeds(src=dst, dst=tmp_path / "again.onnx")


def test_insert_smash_feeds_missing_attn_producer_raises(tmp_path: Path) -> None:
    src = tmp_path / "model.onnx"
    _fused_graph(src)

    def drop_producer(model: onnx.ModelProto) -> None:
        kept = [
            node
            for node in model.graph.node
            if node.name != "/model/layers.0/attn/o_proj/MatMul_Q4"
        ]
        del model.graph.node[:]
        model.graph.node.extend(kept)

    _rewrite(src, drop_producer)

    with pytest.raises(RuntimeError, match="Missing producer"):
        insert_smash_feeds(src=src, dst=tmp_path / "out.onnx")


def test_insert_smash_feeds_wrong_layer0_norm_op_raises(tmp_path: Path) -> None:
    src = tmp_path / "model.onnx"
    _fused_graph(src)

    def rename_op(model: onnx.ModelProto) -> None:
        _node(model, "/model/layers.0/input_layernorm/LayerNorm").op_type = "Identity"

    _rewrite(src, rename_op)

    with pytest.raises(RuntimeError, match="not SimplifiedLayerNormalization"):
        insert_smash_feeds(src=src, dst=tmp_path / "out.onnx")


def test_insert_smash_feeds_layer0_norm_missing_input_raises(tmp_path: Path) -> None:
    src = tmp_path / "model.onnx"
    _fused_graph(src)

    def drop_input(model: onnx.ModelProto) -> None:
        node = _node(model, "/model/layers.0/input_layernorm/LayerNorm")
        del node.input[:]

    _rewrite(src, drop_input)

    with pytest.raises(RuntimeError, match="missing residual or output"):
        insert_smash_feeds(src=src, dst=tmp_path / "out.onnx")


def test_insert_smash_feeds_wrong_skip_op_raises(tmp_path: Path) -> None:
    src = tmp_path / "model.onnx"
    _fused_graph(src)

    def rename_op(model: onnx.ModelProto) -> None:
        _node(
            model, "/model/layers.0/post_attention_layernorm/SkipLayerNorm"
        ).op_type = "Add"

    _rewrite(src, rename_op)

    with pytest.raises(RuntimeError, match="not SkipSimplifiedLayerNormalization"):
        insert_smash_feeds(src=src, dst=tmp_path / "out.onnx")


def test_insert_smash_feeds_skip_one_input_raises(tmp_path: Path) -> None:
    src = tmp_path / "model.onnx"
    _fused_graph(src)

    def drop_residual_slot(model: onnx.ModelProto) -> None:
        skip = _node(model, "/model/layers.0/post_attention_layernorm/SkipLayerNorm")
        attn_out = skip.input[1]
        del skip.input[:]
        skip.input.append(attn_out)

    _rewrite(src, drop_residual_slot)

    with pytest.raises(RuntimeError, match="missing the residual skip input"):
        insert_smash_feeds(src=src, dst=tmp_path / "out.onnx")


def test_insert_smash_feeds_skip_missing_residual_raises(tmp_path: Path) -> None:
    src = tmp_path / "model.onnx"
    _fused_graph(src)

    def drop_residual(model: onnx.ModelProto) -> None:
        skip = _node(model, "/model/layers.0/post_attention_layernorm/SkipLayerNorm")
        skip.input[0] = ""

    _rewrite(src, drop_residual)

    with pytest.raises(RuntimeError, match="missing the residual skip input"):
        insert_smash_feeds(src=src, dst=tmp_path / "out.onnx")


def test_insert_smash_feeds_layer0_norm_missing_output_raises(tmp_path: Path) -> None:
    src = tmp_path / "model.onnx"
    _fused_graph(src)

    def drop_output(model: onnx.ModelProto) -> None:
        node = _node(model, "/model/layers.0/input_layernorm/LayerNorm")
        node.output[0] = ""

    _rewrite(src, drop_output)

    with pytest.raises(RuntimeError, match="missing output_0"):
        insert_smash_feeds(src=src, dst=tmp_path / "out.onnx")


def test_insert_smash_feeds_skip_missing_output_raises(tmp_path: Path) -> None:
    src = tmp_path / "model.onnx"
    _fused_graph(src)

    def drop_output(model: onnx.ModelProto) -> None:
        skip = _node(model, "/model/layers.0/post_attention_layernorm/SkipLayerNorm")
        skip.output[0] = ""

    _rewrite(src, drop_output)

    with pytest.raises(RuntimeError, match="missing output_0"):
        insert_smash_feeds(src=src, dst=tmp_path / "out.onnx")


def test_smash_dtype_missing_cache_raises() -> None:
    model = helper.make_model(helper.make_graph([], "empty", [], []))

    with pytest.raises(RuntimeError, match="past_key_values.0.key"):
        _smash_dtype(model)


def test_apply_rewires_missing_source_raises() -> None:
    node = helper.make_node("Identity", ["kept"], ["out"], name="keep")

    with pytest.raises(RuntimeError, match="missing tensor old"):
        _apply_rewires([node], [("old", "new")])


def test_apply_rewires_missing_target_raises() -> None:
    node = helper.make_node("Identity", ["old"], ["old"], name="keep")

    with pytest.raises(RuntimeError, match="missing tensor new"):
        _apply_rewires([node], [("old", "new")])


def test_smash_inputs_contract_names_are_stable() -> None:
    assert SMASH_INPUTS == (
        "embed_scale",
        "attn_scale",
        "attn_norm",
        "mlp_scale",
        "mlp_norm",
        "wire_attn_disconnect",
        "wire_mlp_disconnect",
        "final_norm",
    )
