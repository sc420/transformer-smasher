"""Insert packed smash feeds into a fused Transformer ONNX graph."""

from pathlib import Path
from typing import Final, Literal

import onnx
from onnx import NodeProto, TensorProto, helper

PACKED_SMASH_INPUTS: Final[tuple[str, ...]] = (
    "attn_scale",
    "attn_norm",
    "mlp_scale",
    "mlp_norm",
    "wire_attn_disconnect",
    "wire_mlp_disconnect",
)
EMBED_SCALE_INPUT: Final[str] = "embed_scale"
FINAL_NORM_INPUT: Final[str] = "final_norm"
SMASH_INPUTS: Final[tuple[str, ...]] = (
    EMBED_SCALE_INPUT,
    *PACKED_SMASH_INPUTS,
    FINAL_NORM_INPUT,
)

_SKIP_OP: Final[str] = "SkipSimplifiedLayerNormalization"
_NORM_OP: Final[str] = "SimplifiedLayerNormalization"
_ONE_NAME: Final[str] = "smash_one"
_Block = Literal["attn", "mlp"]


def insert_smash_feeds(*, src: Path, dst: Path) -> Path:
    """Add the smash graph inputs and wire them through embedding and every layer.

    Healthy feeds leave the exported math unchanged. Layer i reads packed
    index i. Skip-input matching uses the producer of o_proj or down_proj,
    not a fixed SkipLayerNorm slot. Embedding scale multiplies the lookup
    that feeds layer 0.
    """
    model = onnx.load(str(src), load_external_data=False)
    num_layers = _num_layers(model)
    dtype = _smash_dtype(model)
    _reject_existing_smash_inputs(model)
    _add_smash_inputs(model, num_layers=num_layers, dtype=dtype)
    _insert_embed_scale(model)

    nodes = list(model.graph.node)
    by_name = {node.name: node for node in nodes}
    producers = _producers(nodes)
    rewires: list[tuple[str, str]] = []
    insert_before: dict[str, list[NodeProto]] = {}
    insert_after: dict[str, list[NodeProto]] = {}

    for layer in range(num_layers):
        _queue_attn_norm(by_name, layer, rewires, insert_after)
        _queue_block_write(
            by_name=by_name,
            producers=producers,
            layer=layer,
            num_layers=num_layers,
            block="attn",
            insert_before=insert_before,
            insert_after=insert_after,
        )
        _queue_mlp_norm(by_name, layer, rewires, insert_after)
        _queue_block_write(
            by_name=by_name,
            producers=producers,
            layer=layer,
            num_layers=num_layers,
            block="mlp",
            insert_before=insert_before,
            insert_after=insert_after,
        )
    _queue_final_norm(by_name, num_layers, rewires, insert_after)

    patched = _assemble(
        nodes=nodes,
        gathers=_gather_nodes(num_layers),
        insert_before=insert_before,
        insert_after=insert_after,
    )
    _apply_rewires(patched, rewires)
    del model.graph.node[:]
    model.graph.node.extend(patched)
    model.graph.initializer.append(helper.make_tensor(_ONE_NAME, dtype, [], [1.0]))
    for layer in range(num_layers):
        model.graph.initializer.append(
            helper.make_tensor(_index_name(layer), TensorProto.INT64, [], [layer])
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    return dst


def _num_layers(model: onnx.ModelProto) -> int:
    names = {value.name for value in model.graph.input}
    count = 0
    while f"past_key_values.{count}.key" in names:
        count += 1
    if count == 0:
        raise RuntimeError("ONNX is missing past_key_values inputs.")
    return count


def _smash_dtype(model: onnx.ModelProto) -> int:
    for value in model.graph.input:
        if value.name == "past_key_values.0.key":
            return int(value.type.tensor_type.elem_type)
    raise RuntimeError("ONNX is missing past_key_values.0.key.")


def _reject_existing_smash_inputs(model: onnx.ModelProto) -> None:
    names = {value.name for value in model.graph.input}
    clash = [name for name in SMASH_INPUTS if name in names]
    if clash:
        joined = ", ".join(clash)
        raise RuntimeError(f"ONNX already has smash inputs: {joined}.")


def _add_smash_inputs(model: onnx.ModelProto, *, num_layers: int, dtype: int) -> None:
    model.graph.input.append(
        helper.make_tensor_value_info(EMBED_SCALE_INPUT, dtype, [])
    )
    for name in PACKED_SMASH_INPUTS:
        model.graph.input.append(
            helper.make_tensor_value_info(name, dtype, [num_layers])
        )
    model.graph.input.append(
        helper.make_tensor_value_info(FINAL_NORM_INPUT, dtype, [])
    )


def _insert_embed_scale(model: onnx.ModelProto) -> None:
    nodes = list(model.graph.node)
    by_name = {node.name: node for node in nodes}
    producers = _producers(nodes)
    norm = _require_node(by_name, "/model/layers.0/input_layernorm/LayerNorm")
    if not norm.input or not norm.input[0]:
        raise RuntimeError(f"{norm.name} is missing residual or output.")
    embed_out = str(norm.input[0])
    producer = producers.get(embed_out)
    if producer is None:
        raise RuntimeError(f"Missing embedding producer of {embed_out}.")

    scaled = "/model/embed_tokens/embed_scale/output_0"
    scale_node = helper.make_node(
        "Mul",
        inputs=[embed_out, EMBED_SCALE_INPUT],
        outputs=[scaled],
        name="/model/embed_tokens/embed_scale",
    )
    inserted: list[NodeProto] = []
    placed = False
    for node in nodes:
        inserted.append(node)
        if node.name == producer.name:
            inserted.append(scale_node)
            placed = True
    if not placed:
        raise RuntimeError(f"Missing embedding producer node {producer.name}.")
    for node in inserted:
        if node.name == scale_node.name:
            continue
        for index, name in enumerate(node.input):
            if name == embed_out:
                node.input[index] = scaled
    del model.graph.node[:]
    model.graph.node.extend(inserted)


def _producers(nodes: list[NodeProto]) -> dict[str, NodeProto]:
    found: dict[str, NodeProto] = {}
    for node in nodes:
        for output in node.output:
            if output:
                found[output] = node
    return found


def _index_name(layer: int) -> str:
    return f"smash_index_{layer}"


def _gather_name(feed: str, layer: int) -> str:
    return f"smash/{feed}/{layer}"


def _gather_output(feed: str, layer: int) -> str:
    return f"{_gather_name(feed, layer)}/output_0"


def _gather_nodes(num_layers: int) -> list[NodeProto]:
    nodes: list[NodeProto] = []
    for feed in PACKED_SMASH_INPUTS:
        for layer in range(num_layers):
            nodes.append(
                helper.make_node(
                    "Gather",
                    inputs=[feed, _index_name(layer)],
                    outputs=[_gather_output(feed, layer)],
                    name=_gather_name(feed, layer),
                    axis=0,
                )
            )
    return nodes


def _attn_output_name(layer: int) -> str:
    return f"/model/layers.{layer}/attn/o_proj/MatMul/output_0"


def _mlp_output_name(layer: int) -> str:
    return f"/model/layers.{layer}/mlp/down_proj/MatMul/output_0"


def _attn_skip_name(layer: int) -> str:
    return f"/model/layers.{layer}/post_attention_layernorm/SkipLayerNorm"


def _mlp_skip_name(*, layer: int, num_layers: int) -> str:
    if layer + 1 < num_layers:
        return f"/model/layers.{layer + 1}/input_layernorm/SkipLayerNorm"
    return f"/model/layers.{num_layers}/final_norm_layernorm/SkipLayerNorm"


def _require_node(by_name: dict[str, NodeProto], name: str) -> NodeProto:
    node = by_name.get(name)
    if node is None:
        raise RuntimeError(f"Missing {name}.")
    return node


def _require_skip(by_name: dict[str, NodeProto], name: str) -> NodeProto:
    node = _require_node(by_name, name)
    if node.op_type != _SKIP_OP:
        raise RuntimeError(f"{name} is {node.op_type}, not {_SKIP_OP}.")
    return node


def _skip_slots(skip: NodeProto, block_out: str) -> tuple[int, int]:
    matches = [index for index, name in enumerate(skip.input[:2]) if name == block_out]
    if len(matches) != 1:
        raise RuntimeError(
            f"{skip.name} does not read {block_out} on either skip input."
        )
    block_index = matches[0]
    residual_index = 1 - block_index
    if residual_index >= len(skip.input) or not skip.input[residual_index]:
        raise RuntimeError(f"{skip.name} is missing the residual skip input.")
    return residual_index, block_index


def _ensure_skip_sum(skip: NodeProto) -> str:
    while len(skip.output) < 4:
        skip.output.append("")
    if not skip.output[3]:
        skip.output[3] = f"{skip.name}/output_3"
    return str(skip.output[3])


def _require_output_0(node: NodeProto) -> str:
    if not node.output or not node.output[0]:
        raise RuntimeError(f"{node.name} is missing output_0.")
    return str(node.output[0])


def _queue_blend(
    rewires: list[tuple[str, str]],
    insert_after: dict[str, list[NodeProto]],
    *,
    anchor: str,
    prefix: str,
    normalized: str,
    raw: str,
    enabled: str,
) -> None:
    blended = f"{prefix}/output_0"
    blend = _blend_nodes(
        prefix=prefix,
        normalized=normalized,
        raw=raw,
        enabled=enabled,
        output=blended,
    )
    insert_after.setdefault(anchor, []).extend(blend)
    rewires.append((normalized, blended))


def _queue_attn_norm(
    by_name: dict[str, NodeProto],
    layer: int,
    rewires: list[tuple[str, str]],
    insert_after: dict[str, list[NodeProto]],
) -> None:
    if layer == 0:
        norm = _require_node(by_name, "/model/layers.0/input_layernorm/LayerNorm")
        if norm.op_type != _NORM_OP:
            raise RuntimeError(f"{norm.name} is {norm.op_type}, not {_NORM_OP}.")
        if not norm.input:
            raise RuntimeError(f"{norm.name} is missing residual or output.")
        normalized = _require_output_0(norm)
        raw = norm.input[0]
        anchor = norm.name
    else:
        skip = _require_skip(
            by_name, f"/model/layers.{layer}/input_layernorm/SkipLayerNorm"
        )
        normalized = _require_output_0(skip)
        raw = _ensure_skip_sum(skip)
        anchor = skip.name
    _queue_blend(
        rewires,
        insert_after,
        anchor=anchor,
        prefix=f"/model/layers.{layer}/attn_norm",
        normalized=normalized,
        raw=raw,
        enabled=_gather_output("attn_norm", layer),
    )


def _queue_mlp_norm(
    by_name: dict[str, NodeProto],
    layer: int,
    rewires: list[tuple[str, str]],
    insert_after: dict[str, list[NodeProto]],
) -> None:
    skip = _require_skip(by_name, _attn_skip_name(layer))
    _queue_blend(
        rewires,
        insert_after,
        anchor=skip.name,
        prefix=f"/model/layers.{layer}/mlp_norm",
        normalized=_require_output_0(skip),
        raw=_ensure_skip_sum(skip),
        enabled=_gather_output("mlp_norm", layer),
    )


def _queue_final_norm(
    by_name: dict[str, NodeProto],
    num_layers: int,
    rewires: list[tuple[str, str]],
    insert_after: dict[str, list[NodeProto]],
) -> None:
    skip = _require_skip(
        by_name, f"/model/layers.{num_layers}/final_norm_layernorm/SkipLayerNorm"
    )
    _queue_blend(
        rewires,
        insert_after,
        anchor=skip.name,
        prefix="/model/final_norm",
        normalized=_require_output_0(skip),
        raw=_ensure_skip_sum(skip),
        enabled=FINAL_NORM_INPUT,
    )


def _queue_block_write(
    *,
    by_name: dict[str, NodeProto],
    producers: dict[str, NodeProto],
    layer: int,
    num_layers: int,
    block: _Block,
    insert_before: dict[str, list[NodeProto]],
    insert_after: dict[str, list[NodeProto]],
) -> None:
    if block == "attn":
        block_out = _attn_output_name(layer)
        skip_name = _attn_skip_name(layer)
        scale_feed = "attn_scale"
        disconnect_feed = "wire_attn_disconnect"
        scale_prefix = f"/model/layers.{layer}/attn/o_proj/attn_scale"
        wire_prefix = f"/model/layers.{layer}/wire_attn"
    else:
        block_out = _mlp_output_name(layer)
        skip_name = _mlp_skip_name(layer=layer, num_layers=num_layers)
        scale_feed = "mlp_scale"
        disconnect_feed = "wire_mlp_disconnect"
        scale_prefix = f"/model/layers.{layer}/mlp/down_proj/mlp_scale"
        wire_prefix = f"/model/layers.{layer}/wire_mlp"

    producer = producers.get(block_out)
    if producer is None:
        raise RuntimeError(f"Missing producer of {block_out}.")
    skip = _require_skip(by_name, skip_name)
    residual_index, block_index = _skip_slots(skip, block_out)
    residual = skip.input[residual_index]

    scaled = f"{scale_prefix}/output_0"
    scale_node = helper.make_node(
        "Mul",
        inputs=[block_out, _gather_output(scale_feed, layer)],
        outputs=[scaled],
        name=scale_prefix,
    )
    keep = f"{wire_prefix}/keep/output_0"
    wired = f"{wire_prefix}/output_0"
    keep_node = helper.make_node(
        "Sub",
        inputs=[_ONE_NAME, _gather_output(disconnect_feed, layer)],
        outputs=[keep],
        name=f"{wire_prefix}/keep",
    )
    wire_node = helper.make_node(
        "Mul",
        inputs=[residual, keep],
        outputs=[wired],
        name=wire_prefix,
    )
    insert_after.setdefault(producer.name, []).append(scale_node)
    insert_before.setdefault(skip.name, []).extend([keep_node, wire_node])
    skip.input[block_index] = scaled
    skip.input[residual_index] = wired


def _blend_nodes(
    *,
    prefix: str,
    normalized: str,
    raw: str,
    enabled: str,
    output: str,
) -> list[NodeProto]:
    kept = f"{prefix}/kept/output_0"
    inverse = f"{prefix}/inverse/output_0"
    raw_part = f"{prefix}/raw/output_0"
    return [
        helper.make_node(
            "Mul",
            inputs=[normalized, enabled],
            outputs=[kept],
            name=f"{prefix}/kept",
        ),
        helper.make_node(
            "Sub",
            inputs=[_ONE_NAME, enabled],
            outputs=[inverse],
            name=f"{prefix}/inverse",
        ),
        helper.make_node(
            "Mul",
            inputs=[raw, inverse],
            outputs=[raw_part],
            name=f"{prefix}/raw",
        ),
        helper.make_node(
            "Add",
            inputs=[kept, raw_part],
            outputs=[output],
            name=prefix,
        ),
    ]


def _assemble(
    *,
    nodes: list[NodeProto],
    gathers: list[NodeProto],
    insert_before: dict[str, list[NodeProto]],
    insert_after: dict[str, list[NodeProto]],
) -> list[NodeProto]:
    assembled: list[NodeProto] = list(gathers)
    for node in nodes:
        assembled.extend(insert_before.get(node.name, []))
        assembled.append(node)
        assembled.extend(insert_after.get(node.name, []))
    return assembled


def _is_blend_node(name: str) -> bool:
    if name == "/model/final_norm" or name.startswith("/model/final_norm/"):
        return True
    return name.startswith("/model/layers.") and (
        "/attn_norm" in name or "/mlp_norm" in name
    )


def _apply_rewires(nodes: list[NodeProto], rewires: list[tuple[str, str]]) -> None:
    mapping = dict(rewires)
    produced = {output for node in nodes for output in node.output if output}
    for old, new in rewires:
        if old not in produced:
            raise RuntimeError(f"Cannot rewire missing tensor {old}.")
        if new not in produced:
            raise RuntimeError(f"Cannot rewire onto missing tensor {new}.")
    for node in nodes:
        if _is_blend_node(node.name):
            continue
        for index, name in enumerate(node.input):
            replacement = mapping.get(name)
            if replacement is not None:
                node.input[index] = replacement
