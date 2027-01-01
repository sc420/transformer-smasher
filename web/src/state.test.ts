import { describe, expect, it } from "vitest";
import {
  headLook,
  healthyNumber,
  healthySmash,
  isHealthy,
  layerLook,
  layerMuted,
  muteLayer,
  packFeeds,
  partLook,
  pickSecondBest,
  resetHead,
  resetLayer,
  selectHead,
  selectLayer,
  setAttnScale,
  setAttnSkip,
  setBan,
  setNthBest,
  setWireOff,
  smashCount,
} from "./state";

describe("healthySmash", () => {
  it("starts at rest", () => {
    const smash = healthySmash(2);

    expect(isHealthy(smash)).toBe(true);
    expect(smashCount(smash)).toBe(0);
    expect(selectLayer(0)).toEqual({ kind: "layer", layer: 0, part: "attn" });
    expect(selectHead()).toEqual({ kind: "head", part: "lm_head" });
  });
});

describe("muteLayer", () => {
  it("zeros Attention and MLP scale and leaves RMSNorm healthy", () => {
    const smash = muteLayer(healthySmash(2), 1);

    expect(partLook(smash, { kind: "layer", layer: 1, part: "attn" })).toBe("smashed");
    expect(partLook(smash, { kind: "layer", layer: 1, part: "mlp" })).toBe("smashed");
    expect(partLook(smash, { kind: "layer", layer: 1, part: "attn_norm" })).toBe("healthy");
    expect(partLook(smash, { kind: "layer", layer: 1, part: "mlp_norm" })).toBe("healthy");
    expect(layerLook(smash, 1)).toBe("smashed");
    expect(layerMuted(smash, 1)).toBe(true);
  });

  it("restores cut residuals on that layer and leaves RMSNorm skip", () => {
    let smash = setWireOff(healthySmash(2), 1, "wire_attn", true);
    smash = setWireOff(smash, 1, "wire_mlp", true);
    smash = setAttnSkip(smash, 1, true);

    smash = muteLayer(smash, 1);

    expect(partLook(smash, { kind: "layer", layer: 1, part: "wire_attn" })).toBe("healthy");
    expect(partLook(smash, { kind: "layer", layer: 1, part: "wire_mlp" })).toBe("healthy");
    expect(partLook(smash, { kind: "layer", layer: 1, part: "attn_norm" })).toBe("smashed");
    expect(layerMuted(smash, 1)).toBe(true);
  });

  it("is not muted while a residual is still cut", () => {
    let smash = muteLayer(healthySmash(1), 0);
    smash = setWireOff(smash, 0, "wire_attn", true);

    expect(layerMuted(smash, 0)).toBe(false);
  });
});

describe("resetLayer", () => {
  it("restores one layer and leaves the others", () => {
    let smash = muteLayer(healthySmash(2), 0);
    smash = setWireOff(smash, 1, "wire_attn", true);

    smash = resetLayer(smash, 0);

    expect(layerLook(smash, 0)).toBe("healthy");
    expect(layerLook(smash, 1)).toBe("smashed");
  });
});

describe("setAttnScale", () => {
  it("marks a scale other than 1 as smashed", () => {
    const smash = setAttnScale(healthySmash(1), 0, -1);

    expect(partLook(smash, { kind: "layer", layer: 0, part: "attn" })).toBe("smashed");
  });
});

describe("setAttnSkip", () => {
  it("marks skip RMSNorm as smashed", () => {
    const smash = setAttnSkip(healthySmash(1), 0, true);

    expect(partLook(smash, { kind: "layer", layer: 0, part: "attn_norm" })).toBe("smashed");
    expect(layerLook(smash, 0)).toBe("smashed");
  });
});

describe("pickSecondBest", () => {
  it("marks the LM head as smashed", () => {
    const smash = pickSecondBest(healthySmash(1));

    expect(headLook(smash)).toBe("smashed");
  });
});

describe("resetHead", () => {
  it("clears Final RMSNorm, bans, and Nth best", () => {
    let smash = pickSecondBest(healthySmash(1));
    smash = setBan(smash, "eos", true);
    smash = setNthBest(smash, 4);

    smash = resetHead(smash);

    expect(headLook(smash)).toBe("healthy");
  });
});

describe("packFeeds", () => {
  it("packs skip as 0 and disconnect as 1", () => {
    let smash = setAttnSkip(healthySmash(2), 0, true);
    smash = setWireOff(smash, 1, "wire_mlp", true);
    smash = muteLayer(smash, 0);

    const feeds = packFeeds(smash);

    expect([...feeds.embed_scale]).toEqual([1]);
    expect([...feeds.attn_scale]).toEqual([0, 1]);
    expect([...feeds.attn_norm]).toEqual([0, 1]);
    expect([...feeds.mlp_scale]).toEqual([0, 1]);
    expect([...feeds.wire_mlp_disconnect]).toEqual([0, 1]);
    expect([...feeds.final_norm]).toEqual([1]);
  });
});

describe("smashCount", () => {
  it("counts smashed inner nodes", () => {
    let smash = muteLayer(healthySmash(2), 0);
    smash = pickSecondBest(smash);

    expect(smashCount(smash)).toBe(3);
  });

  it("counts tokenizer toggles and embedding scale", () => {
    let smash = healthySmash(1);
    smash = { ...smash, splitChars: true, reverseTokens: true, embedScale: 0 };

    expect(smashCount(smash)).toBe(3);
    expect(isHealthy(smash)).toBe(false);
  });
});

describe("healthyNumber", () => {
  it("uses the healthy value for blank or invalid text", () => {
    expect(healthyNumber("", 1)).toBe(1);
    expect(healthyNumber("nope", 1)).toBe(1);
    expect(healthyNumber("-1", 1)).toBe(-1);
  });
});
