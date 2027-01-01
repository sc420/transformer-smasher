import { describe, expect, it } from "vitest";
import { packSmashFeeds } from "./feeds";

describe("packSmashFeeds", () => {
  it("packs inspector values into the graph inputs", () => {
    const feeds = packSmashFeeds({
      embedScale: -1,
      attnScale: [0, 1],
      attnNorm: [0, 1],
      mlpScale: [1, -1],
      mlpNorm: [1, 1],
      wireAttnDisconnect: [1, 0],
      wireMlpDisconnect: [0, 1],
      finalNorm: 0,
    });

    expect([...feeds.embed_scale]).toEqual([-1]);
    expect([...feeds.attn_scale]).toEqual([0, 1]);
    expect([...feeds.attn_norm]).toEqual([0, 1]);
    expect([...feeds.mlp_scale]).toEqual([1, -1]);
    expect([...feeds.mlp_norm]).toEqual([1, 1]);
    expect([...feeds.wire_attn_disconnect]).toEqual([1, 0]);
    expect([...feeds.wire_mlp_disconnect]).toEqual([0, 1]);
    expect([...feeds.final_norm]).toEqual([0]);
  });
});
