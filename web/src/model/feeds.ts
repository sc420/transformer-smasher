export const EMBED_SCALE_INPUT = "embed_scale";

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
  embed_scale: Float32Array;
  attn_scale: Float32Array;
  attn_norm: Float32Array;
  mlp_scale: Float32Array;
  mlp_norm: Float32Array;
  wire_attn_disconnect: Float32Array;
  wire_mlp_disconnect: Float32Array;
  final_norm: Float32Array;
};

export type SmashValues = {
  embedScale: number;
  attnScale: readonly number[];
  attnNorm: readonly number[];
  mlpScale: readonly number[];
  mlpNorm: readonly number[];
  wireAttnDisconnect: readonly number[];
  wireMlpDisconnect: readonly number[];
  finalNorm: number;
};

export function packSmashFeeds(values: SmashValues): SmashFeeds {
  return {
    embed_scale: Float32Array.from([values.embedScale]),
    attn_scale: Float32Array.from(values.attnScale),
    attn_norm: Float32Array.from(values.attnNorm),
    mlp_scale: Float32Array.from(values.mlpScale),
    mlp_norm: Float32Array.from(values.mlpNorm),
    wire_attn_disconnect: Float32Array.from(values.wireAttnDisconnect),
    wire_mlp_disconnect: Float32Array.from(values.wireMlpDisconnect),
    final_norm: Float32Array.from([values.finalNorm]),
  };
}
