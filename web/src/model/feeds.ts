export const PACKED_SMASH_INPUTS = [
  "attn_scale",
  "attn_norm",
  "mlp_scale",
  "mlp_norm",
  "wire_attn_disconnect",
  "wire_mlp_disconnect",
] as const;

export const FINAL_NORM_INPUT = "final_norm";

export type SmashFeeds = {
  attn_scale: Float32Array;
  attn_norm: Float32Array;
  mlp_scale: Float32Array;
  mlp_norm: Float32Array;
  wire_attn_disconnect: Float32Array;
  wire_mlp_disconnect: Float32Array;
  final_norm: Float32Array;
};

export function healthySmashFeeds(numLayers: number): SmashFeeds {
  return {
    attn_scale: filled(numLayers, 1),
    attn_norm: filled(numLayers, 1),
    mlp_scale: filled(numLayers, 1),
    mlp_norm: filled(numLayers, 1),
    wire_attn_disconnect: filled(numLayers, 0),
    wire_mlp_disconnect: filled(numLayers, 0),
    final_norm: Float32Array.from([1]),
  };
}

export function muteAttnLayer(feeds: SmashFeeds, layer: number): SmashFeeds {
  const smashed = copySmashFeeds(feeds);
  if (layer < 0 || layer >= smashed.attn_scale.length) {
    throw new Error(`Layer ${layer} is out of range.`);
  }
  smashed.attn_scale[layer] = 0;
  return smashed;
}

function copySmashFeeds(feeds: SmashFeeds): SmashFeeds {
  return {
    attn_scale: feeds.attn_scale.slice(),
    attn_norm: feeds.attn_norm.slice(),
    mlp_scale: feeds.mlp_scale.slice(),
    mlp_norm: feeds.mlp_norm.slice(),
    wire_attn_disconnect: feeds.wire_attn_disconnect.slice(),
    wire_mlp_disconnect: feeds.wire_mlp_disconnect.slice(),
    final_norm: feeds.final_norm.slice(),
  };
}

function filled(numLayers: number, value: number): Float32Array {
  const values = new Float32Array(numLayers);
  values.fill(value);
  return values;
}
