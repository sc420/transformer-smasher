import { describe, expect, it } from "vitest";
import { applyRandomSmash, smashTargets } from "./random_smash";
import { healthySmash, isHealthy, smashCount } from "./state";

describe("applyRandomSmash", () => {
  it("clears old smashes and applies the curated list in order", () => {
    let smash = healthySmash(16);

    let next = applyRandomSmash(smash, 1);
    expect(next.smash.nthBest).toBe(2);
    expect(next.selection).toEqual({ kind: "head", part: "lm_head" });

    next = applyRandomSmash(next.smash, 2);
    expect(next.smash.bans.digits).toBe(true);
    expect(next.smash.nthBest).toBe(1);
    expect(next.selection).toEqual({ kind: "head", part: "lm_head" });

    next = applyRandomSmash(next.smash, 3);
    expect(next.smash.reverseTokens).toBe(true);
    expect(next.smash.bans.digits).toBe(false);
    expect(next.selection).toEqual({ kind: "tokenizer" });

    next = applyRandomSmash(next.smash, 4);
    expect(next.smash.attnScale[11]).toBe(-1);
    expect(next.smash.mlpScale[11]).toBe(1);
    expect(next.smash.reverseTokens).toBe(false);
    expect(next.selection).toEqual({ kind: "layer", layer: 11, part: "attn" });

    next = applyRandomSmash(next.smash, 5);
    expect(next.smash.attnScale[0]).toBe(0);
    expect(next.smash.mlpScale[0]).toBe(0);
    expect(next.smash.attnScale[11]).toBe(1);
    expect(next.selection).toEqual({ kind: "layer", layer: 0, part: "attn" });
    expect(isHealthy(next.smash)).toBe(false);
    expect(smashCount(next.smash)).toBe(2);
  });

  it("picks one random smash from the smashable parts", () => {
    const next = applyRandomSmash(healthySmash(4), 6, () => 0);

    expect(next.smash.splitChars).toBe(true);
    expect(next.selection).toEqual({ kind: "tokenizer" });
    expect(smashCount(next.smash)).toBe(1);
  });

  it("keeps Ban EOS as one smashable part", () => {
    const next = applyRandomSmash(healthySmash(4), 6, () => targetRandom(4, "ban_eos"));

    expect(next.smash.bans.eos).toBe(true);
    expect(next.selection).toEqual({ kind: "head", part: "lm_head" });
    expect(smashCount(next.smash)).toBe(1);
  });
});

function targetRandom(numLayers: number, kind: "ban_eos"): number {
  const targets = smashTargets(numLayers);
  const index = targets.findIndex((target) => target.kind === kind);
  return (index + 0.5) / targets.length;
}
