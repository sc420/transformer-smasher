import { describe, expect, it } from "vitest";
import { healthySmashFeeds, muteAttnLayer } from "./feeds";

describe("healthySmashFeeds", () => {
  it("returns rest values for every smash input", () => {
    const feeds = healthySmashFeeds(3);

    expect([...feeds.attn_scale]).toEqual([1, 1, 1]);
    expect([...feeds.attn_norm]).toEqual([1, 1, 1]);
    expect([...feeds.mlp_scale]).toEqual([1, 1, 1]);
    expect([...feeds.mlp_norm]).toEqual([1, 1, 1]);
    expect([...feeds.wire_attn_disconnect]).toEqual([0, 0, 0]);
    expect([...feeds.wire_mlp_disconnect]).toEqual([0, 0, 0]);
    expect([...feeds.final_norm]).toEqual([1]);
  });
});

describe("muteAttnLayer", () => {
  it("zeros one attention scale and leaves the original feeds", () => {
    const healthy = healthySmashFeeds(3);

    const smashed = muteAttnLayer(healthy, 1);

    expect([...smashed.attn_scale]).toEqual([1, 0, 1]);
    expect([...healthy.attn_scale]).toEqual([1, 1, 1]);
    expect([...smashed.mlp_scale]).toEqual([1, 1, 1]);
  });

  it("throws when the layer is out of range", () => {
    const feeds = healthySmashFeeds(2);

    expect(() => muteAttnLayer(feeds, 2)).toThrow("Layer 2 is out of range.");
  });
});
