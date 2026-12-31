import { describe, expect, it } from "vitest";
import { clampMaxNewTokens, defaultSettings } from "./settings";

describe("defaultSettings", () => {
  it("starts at 256 tokens with token IDs hidden", () => {
    expect(defaultSettings()).toEqual({
      maxNewTokens: 256,
      showTokenIds: false,
    });
  });
});

describe("clampMaxNewTokens", () => {
  it("uses 256 for blank or invalid text", () => {
    expect(clampMaxNewTokens("")).toBe(256);
    expect(clampMaxNewTokens("nope")).toBe(256);
  });

  it("keeps the 1 to 2048 range", () => {
    expect(clampMaxNewTokens("0")).toBe(1);
    expect(clampMaxNewTokens("12.6")).toBe(13);
    expect(clampMaxNewTokens("9999")).toBe(2048);
  });
});
