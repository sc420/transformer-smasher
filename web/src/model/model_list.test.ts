import { describe, expect, it } from "vitest";
import { defaultModel, MODELS, requireModel } from "./model_list";

describe("MODELS", () => {
  it("lists the four built-in Instruct models", () => {
    expect(MODELS.map((model) => model.id)).toEqual([
      "smollm2-360m",
      "llama-1b",
      "qwen2.5-1.5b",
      "qwen2.5-3b",
    ]);
  });

  it("picks Llama on desktop and SmolLM2 on a phone", () => {
    expect(defaultModel(false).id).toBe("llama-1b");
    expect(defaultModel(true).id).toBe("smollm2-360m");
  });

  it("throws when the picker value is unknown", () => {
    expect(() => requireModel("llama-3b")).toThrow("Unknown model llama-3b.");
  });
});
