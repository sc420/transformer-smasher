import { packSmashFeeds, type SmashFeeds } from "./model/feeds";
import { banWords, type BanFlags } from "./model/tokenizer";

export type Look = "healthy" | "smashed";

export type LayerPart =
  | "attn_norm"
  | "wire_attn"
  | "attn"
  | "mlp_norm"
  | "wire_mlp"
  | "mlp";

export type HeadPart = "final_norm" | "lm_head";

export type Selection =
  | { kind: "layer"; layer: number; part: LayerPart }
  | { kind: "head"; part: HeadPart };

export type Smash = {
  attnScale: number[];
  attnSkip: boolean[];
  mlpScale: number[];
  mlpSkip: boolean[];
  wireAttnOff: boolean[];
  wireMlpOff: boolean[];
  finalSkip: boolean;
  bans: BanFlags;
  nthBest: number;
};

export const HEALTHY_SCALE = 1;
export const HEALTHY_NTH_BEST = 1;

export function healthySmash(numLayers: number): Smash {
  return {
    attnScale: filled(numLayers, HEALTHY_SCALE),
    attnSkip: filled(numLayers, false),
    mlpScale: filled(numLayers, HEALTHY_SCALE),
    mlpSkip: filled(numLayers, false),
    wireAttnOff: filled(numLayers, false),
    wireMlpOff: filled(numLayers, false),
    finalSkip: false,
    bans: healthyBans(),
    nthBest: HEALTHY_NTH_BEST,
  };
}

export function healthyBans(): BanFlags {
  return {
    eos: false,
    digits: false,
    vowels: false,
    punct: false,
    spaces: false,
    nonAscii: false,
    words: "",
  };
}

export function selectLayer(layer: number): Selection {
  return { kind: "layer", layer, part: "attn" };
}

export function selectHead(): Selection {
  return { kind: "head", part: "lm_head" };
}

export function packFeeds(smash: Smash): SmashFeeds {
  return packSmashFeeds({
    attnScale: smash.attnScale,
    attnNorm: smash.attnSkip.map((skip) => (skip ? 0 : 1)),
    mlpScale: smash.mlpScale,
    mlpNorm: smash.mlpSkip.map((skip) => (skip ? 0 : 1)),
    wireAttnDisconnect: smash.wireAttnOff.map((off) => (off ? 1 : 0)),
    wireMlpDisconnect: smash.wireMlpOff.map((off) => (off ? 1 : 0)),
    finalNorm: smash.finalSkip ? 0 : 1,
  });
}

export function healthyNumber(raw: string, healthy: number): number {
  if (raw.trim() === "") {
    return healthy;
  }
  const value = Number(raw);
  if (!Number.isFinite(value)) {
    return healthy;
  }
  return value;
}

export function muteLayer(smash: Smash, layer: number): Smash {
  const next = copySmash(smash);
  next.attnScale[layer] = 0;
  next.mlpScale[layer] = 0;
  next.wireAttnOff[layer] = false;
  next.wireMlpOff[layer] = false;
  return next;
}

export function resetLayer(smash: Smash, layer: number): Smash {
  const next = copySmash(smash);
  next.attnScale[layer] = HEALTHY_SCALE;
  next.attnSkip[layer] = false;
  next.mlpScale[layer] = HEALTHY_SCALE;
  next.mlpSkip[layer] = false;
  next.wireAttnOff[layer] = false;
  next.wireMlpOff[layer] = false;
  return next;
}

export function resetHead(smash: Smash): Smash {
  const next = copySmash(smash);
  next.finalSkip = false;
  next.bans = healthyBans();
  next.nthBest = HEALTHY_NTH_BEST;
  return next;
}

export function pickSecondBest(smash: Smash): Smash {
  const next = copySmash(smash);
  next.nthBest = 2;
  return next;
}

export function setWireOff(
  smash: Smash,
  layer: number,
  part: "wire_attn" | "wire_mlp",
  off: boolean,
): Smash {
  const next = copySmash(smash);
  if (part === "wire_attn") {
    next.wireAttnOff[layer] = off;
  } else {
    next.wireMlpOff[layer] = off;
  }
  return next;
}

export function setAttnScale(smash: Smash, layer: number, scale: number): Smash {
  const next = copySmash(smash);
  next.attnScale[layer] = scale;
  return next;
}

export function setMlpScale(smash: Smash, layer: number, scale: number): Smash {
  const next = copySmash(smash);
  next.mlpScale[layer] = scale;
  return next;
}

export function setAttnSkip(smash: Smash, layer: number, skip: boolean): Smash {
  const next = copySmash(smash);
  next.attnSkip[layer] = skip;
  return next;
}

export function setMlpSkip(smash: Smash, layer: number, skip: boolean): Smash {
  const next = copySmash(smash);
  next.mlpSkip[layer] = skip;
  return next;
}

export function setFinalSkip(smash: Smash, skip: boolean): Smash {
  const next = copySmash(smash);
  next.finalSkip = skip;
  return next;
}

export function setBan(smash: Smash, key: keyof BanFlags, value: boolean | string): Smash {
  const next = copySmash(smash);
  if (key === "words") {
    next.bans.words = String(value);
  } else {
    next.bans[key] = Boolean(value);
  }
  return next;
}

export function setNthBest(smash: Smash, nthBest: number): Smash {
  const next = copySmash(smash);
  next.nthBest = nthBest;
  return next;
}

export function scaleLook(scale: number): Look {
  return scale === HEALTHY_SCALE ? "healthy" : "smashed";
}

export function layerMuted(smash: Smash, layer: number): boolean {
  return (
    smash.attnScale[layer] === 0 &&
    smash.mlpScale[layer] === 0 &&
    !smash.wireAttnOff[layer] &&
    !smash.wireMlpOff[layer]
  );
}

export function layerHealthy(smash: Smash, layer: number): boolean {
  return (
    smash.attnScale[layer] === HEALTHY_SCALE &&
    smash.mlpScale[layer] === HEALTHY_SCALE &&
    !smash.attnSkip[layer] &&
    !smash.mlpSkip[layer] &&
    !smash.wireAttnOff[layer] &&
    !smash.wireMlpOff[layer]
  );
}

export function headHealthy(smash: Smash): boolean {
  return headLook(smash) === "healthy";
}

export function smashCount(smash: Smash): number {
  let count = 0;
  for (let layer = 0; layer < smash.attnScale.length; layer += 1) {
    count += layerSmashCount(smash, layer);
  }
  if (smash.finalSkip) {
    count += 1;
  }
  if (headSmashed(smash)) {
    count += 1;
  }
  return count;
}

export function layerLook(smash: Smash, layer: number): Look {
  const looks = [
    scaleLook(smash.attnScale[layer]),
    smash.attnSkip[layer] ? "smashed" : "healthy",
    smash.wireAttnOff[layer] ? "smashed" : "healthy",
    scaleLook(smash.mlpScale[layer]),
    smash.mlpSkip[layer] ? "smashed" : "healthy",
    smash.wireMlpOff[layer] ? "smashed" : "healthy",
  ] as const;
  return looks.includes("smashed") ? "smashed" : "healthy";
}

export function bansActive(bans: BanFlags): boolean {
  return (
    bans.eos ||
    bans.digits ||
    bans.vowels ||
    bans.punct ||
    bans.spaces ||
    bans.nonAscii ||
    banWords(bans.words).length > 0
  );
}

export function headLook(smash: Smash): Look {
  return headSmashed(smash) || smash.finalSkip ? "smashed" : "healthy";
}

export function partLook(smash: Smash, selection: Selection): Look {
  if (selection.kind === "head") {
    if (selection.part === "final_norm") {
      return smash.finalSkip ? "smashed" : "healthy";
    }
    return headSmashed(smash) ? "smashed" : "healthy";
  }
  const { layer, part } = selection;
  if (part === "attn") {
    return scaleLook(smash.attnScale[layer]);
  }
  if (part === "mlp") {
    return scaleLook(smash.mlpScale[layer]);
  }
  if (part === "attn_norm") {
    return smash.attnSkip[layer] ? "smashed" : "healthy";
  }
  if (part === "mlp_norm") {
    return smash.mlpSkip[layer] ? "smashed" : "healthy";
  }
  if (part === "wire_attn") {
    return smash.wireAttnOff[layer] ? "smashed" : "healthy";
  }
  return smash.wireMlpOff[layer] ? "smashed" : "healthy";
}

export function isHealthy(smash: Smash): boolean {
  for (let layer = 0; layer < smash.attnScale.length; layer += 1) {
    if (layerLook(smash, layer) !== "healthy") {
      return false;
    }
  }
  return headLook(smash) === "healthy";
}

function layerSmashCount(smash: Smash, layer: number): number {
  let count = 0;
  if (smash.attnScale[layer] !== HEALTHY_SCALE) {
    count += 1;
  }
  if (smash.attnSkip[layer]) {
    count += 1;
  }
  if (smash.wireAttnOff[layer]) {
    count += 1;
  }
  if (smash.mlpScale[layer] !== HEALTHY_SCALE) {
    count += 1;
  }
  if (smash.mlpSkip[layer]) {
    count += 1;
  }
  if (smash.wireMlpOff[layer]) {
    count += 1;
  }
  return count;
}

function headSmashed(smash: Smash): boolean {
  return bansActive(smash.bans) || smash.nthBest !== HEALTHY_NTH_BEST;
}

function copySmash(smash: Smash): Smash {
  return {
    attnScale: smash.attnScale.slice(),
    attnSkip: smash.attnSkip.slice(),
    mlpScale: smash.mlpScale.slice(),
    mlpSkip: smash.mlpSkip.slice(),
    wireAttnOff: smash.wireAttnOff.slice(),
    wireMlpOff: smash.wireMlpOff.slice(),
    finalSkip: smash.finalSkip,
    bans: { ...smash.bans },
    nthBest: smash.nthBest,
  };
}

function filled<T>(numLayers: number, value: T): T[] {
  return Array.from({ length: numLayers }, () => value);
}
