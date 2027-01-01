import {
  healthySmash,
  muteLayer,
  pickSecondBest,
  selectEmbedding,
  selectHead,
  selectLayer,
  selectTokenizer,
  setSplitChars,
  setReverseTokens,
  setEmbedScale,
  setAttnScale,
  setAttnSkip,
  setMlpScale,
  setMlpSkip,
  setWireOff,
  setFinalSkip,
  setBan,
  type LayerPart,
  type Selection,
  type Smash,
} from "./state";

export type RandomSmashResult = {
  smash: Smash;
  selection: Selection;
};

export type RandomTarget =
  | { kind: "split_chars" }
  | { kind: "reverse_tokens" }
  | { kind: "embed" }
  | { kind: "layer"; layer: number; part: LayerPart }
  | { kind: "final_norm" }
  | { kind: "ban_eos" }
  | { kind: "second_best" };

const LAYER_PARTS: LayerPart[] = [
  "attn_norm",
  "wire_attn",
  "attn",
  "mlp_norm",
  "wire_mlp",
  "mlp",
];

const CURATED: Array<(smash: Smash) => RandomSmashResult> = [
  (smash) => ({ smash: pickSecondBest(smash), selection: selectHead() }),
  (smash) => ({ smash: setBan(smash, "digits", true), selection: selectHead() }),
  (smash) => ({
    smash: setReverseTokens(smash, true),
    selection: selectTokenizer(),
  }),
  (smash) => ({
    smash: setAttnScale(smash, 11, -1),
    selection: { kind: "layer", layer: 11, part: "attn" },
  }),
  (smash) => ({ smash: muteLayer(smash, 0), selection: selectLayer(0) }),
];

export function applyRandomSmash(
  smash: Smash,
  click: number,
  random: () => number = Math.random,
): RandomSmashResult {
  const cleared = healthySmash(smash.attnScale.length);
  const curated = CURATED[click - 1];
  if (curated) {
    return curated(cleared);
  }
  return randomSmash(cleared, random);
}

function randomSmash(smash: Smash, random: () => number): RandomSmashResult {
  const targets = smashTargets(smash.attnScale.length);
  return applyTarget(smash, targets[pickIndex(targets.length, random)], random);
}

export function smashTargets(numLayers: number): RandomTarget[] {
  const targets: RandomTarget[] = [
    { kind: "split_chars" },
    { kind: "reverse_tokens" },
    { kind: "embed" },
  ];
  for (let layer = 0; layer < numLayers; layer += 1) {
    for (const part of LAYER_PARTS) {
      targets.push({ kind: "layer", layer, part });
    }
  }
  targets.push({ kind: "final_norm" }, { kind: "ban_eos" }, { kind: "second_best" });
  return targets;
}

function applyTarget(
  smash: Smash,
  target: RandomTarget,
  random: () => number,
): RandomSmashResult {
  if (target.kind === "split_chars") {
    return {
      smash: setSplitChars(smash, true),
      selection: selectTokenizer(),
    };
  }
  if (target.kind === "reverse_tokens") {
    return {
      smash: setReverseTokens(smash, true),
      selection: selectTokenizer(),
    };
  }
  if (target.kind === "embed") {
    const scale = random() < 0.5 ? 0 : -1;
    return { smash: setEmbedScale(smash, scale), selection: selectEmbedding() };
  }
  if (target.kind === "layer") {
    return layerPartSmash(smash, target.layer, target.part, random);
  }
  if (target.kind === "final_norm") {
    return {
      smash: setFinalSkip(smash, true),
      selection: { kind: "head", part: "final_norm" },
    };
  }
  if (target.kind === "ban_eos") {
    return { smash: setBan(smash, "eos", true), selection: selectHead() };
  }
  return { smash: pickSecondBest(smash), selection: selectHead() };
}

function layerPartSmash(
  smash: Smash,
  layer: number,
  part: LayerPart,
  random: () => number,
): RandomSmashResult {
  const selection = { kind: "layer" as const, layer, part };
  if (part === "attn" || part === "mlp") {
    const scale = random() < 0.5 ? 0 : -1;
    return {
      smash: part === "attn"
        ? setAttnScale(smash, layer, scale)
        : setMlpScale(smash, layer, scale),
      selection,
    };
  }
  if (part === "attn_norm") {
    return { smash: setAttnSkip(smash, layer, true), selection };
  }
  if (part === "mlp_norm") {
    return { smash: setMlpSkip(smash, layer, true), selection };
  }
  return { smash: setWireOff(smash, layer, part, true), selection };
}

function pickIndex(length: number, random: () => number): number {
  return Math.min(length - 1, Math.floor(random() * length));
}
