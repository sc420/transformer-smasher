"""Insert attn_scale into a fused Llama ONNX graph."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper

from transformer_destroyer.internal.constants import SMASH_LAYER

ATTN_SCALE_INPUT: str = "attn_scale"


def _attn_output_name(layer_index: int) -> str:
    return f"/model/layers.{layer_index}/attn/o_proj/MatMul/output_0"


def _skip_norm_name(layer_index: int) -> str:
    return f"/model/layers.{layer_index}/post_attention_layernorm/SkipLayerNorm"


def _num_layers(model: onnx.ModelProto) -> int:
    names = {value.name for value in model.graph.input}
    count = 0
    while f"past_key_values.{count}.key" in names:
        count += 1
    if count == 0:
        raise RuntimeError("ONNX is missing past_key_values inputs.")
    return count


def insert_attn_scale(
    src: Path,
    dst: Path,
    layer_index: int | None = SMASH_LAYER,
) -> Path:
    """Scale attention writes with a new graph input named attn_scale.

    The fused graph adds attention through SkipLayerNorm, so the knob is a Mul
    on that layer's attention output. If layer_index is None, every layer shares
    that one scale.
    """
    model = onnx.load(str(src), load_external_data=False)
    num_layers = _num_layers(model)
    layers = range(num_layers) if layer_index is None else (layer_index,)
    scale_dtype = TensorProto.FLOAT16
    for value in model.graph.input:
        if value.name == "past_key_values.0.key":
            scale_dtype = value.type.tensor_type.elem_type
            break

    model.graph.input.append(
        helper.make_tensor_value_info(ATTN_SCALE_INPUT, scale_dtype, [])
    )
    nodes = list(model.graph.node)
    for index in layers:
        attn_out = _attn_output_name(index)
        skip_name = _skip_norm_name(index)
        scaled = f"/model/layers.{index}/attn/o_proj/attn_scale/output_0"
        skip_node = next((node for node in nodes if node.name == skip_name), None)
        if skip_node is None:
            raise RuntimeError(f"Missing {skip_name} in {src}.")
        if skip_node.input[1] != attn_out:
            raise RuntimeError(f"{skip_name} does not read {attn_out}.")
        mul = helper.make_node(
            "Mul",
            inputs=[attn_out, ATTN_SCALE_INPUT],
            outputs=[scaled],
            name=f"/model/layers.{index}/attn/o_proj/attn_scale",
        )
        skip_node.input[1] = scaled
        insert_at = next(i for i, node in enumerate(nodes) if node.name == skip_name)
        nodes.insert(insert_at, mul)

    del model.graph.node[:]
    model.graph.node.extend(nodes)

    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    return dst
