import { describe, expect, it } from "vitest";
import { lastTokenLogits, pickNextToken } from "./logits";

describe("lastTokenLogits", () => {
  it("returns the last sequence row", () => {
    const logits = {
      data: Float32Array.from([1, 9, 2, 0, 3, 8]),
      dims: [1, 2, 3],
    };

    expect([...lastTokenLogits(logits)]).toEqual([0, 3, 8]);
  });
});

describe("pickNextToken", () => {
  const logits = Float32Array.from([0.1, 0.4, 0.3, 0.2]);
  const none = new Uint8Array(4);

  it("picks the greedy token when nth best is 1", () => {
    expect(pickNextToken(logits, none, 1)).toBe(1);
  });

  it("picks the second best token", () => {
    expect(pickNextToken(logits, none, 2)).toBe(2);
  });

  it("skips banned tokens before ranking", () => {
    expect(pickNextToken(logits, banMask(4, [1]), 1)).toBe(2);
  });

  it("clamps to the last valid token when fewer than n remain", () => {
    expect(pickNextToken(logits, banMask(4, [1, 2, 3]), 4)).toBe(0);
  });

  it("returns null when every token is banned", () => {
    expect(pickNextToken(logits, banMask(4, [0, 1, 2, 3]), 1)).toBeNull();
  });

  it("uses healthy nth best when the rank is blank", () => {
    expect(pickNextToken(logits, none, Number.NaN)).toBe(1);
  });

  it("picks the lower id when two logits tie", () => {
    const tied = Float32Array.from([0.2, 0.5, 0.5, 0.1]);

    expect(pickNextToken(tied, none, 1)).toBe(1);
    expect(pickNextToken(tied, none, 2)).toBe(2);
  });

  it("skips negative infinity logits", () => {
    const blocked = Float32Array.from([0.1, Number.NEGATIVE_INFINITY, 0.3, 0.2]);

    expect(pickNextToken(blocked, none, 1)).toBe(2);
    expect(pickNextToken(blocked, none, 2)).toBe(3);
  });

  it("returns null when every remaining logit is negative infinity", () => {
    const blocked = Float32Array.from([
      Number.NEGATIVE_INFINITY,
      Number.NEGATIVE_INFINITY,
    ]);

    expect(pickNextToken(blocked, new Uint8Array(2), 1)).toBeNull();
  });
});

function banMask(size: number, ids: readonly number[]): Uint8Array {
  const banned = new Uint8Array(size);
  for (const id of ids) {
    banned[id] = 1;
  }
  return banned;
}
