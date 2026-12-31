import { describe, expect, it } from "vitest";
import { downloadLabel, modelFileUrls, shouldCache } from "./cache";

describe("downloadLabel", () => {
  it("shows loaded and total MB plus percent", () => {
    expect(downloadLabel(123_000_000, 1_100_000_000)).toBe(
      "Downloading model 123 / 1100 MB · 11%",
    );
  });

  it("shows loaded MB when the total is unknown", () => {
    expect(downloadLabel(123_000_000, 0)).toBe("Downloading model 123 MB");
  });
});

describe("shouldCache", () => {
  it("stores a full file and skips a partial response", () => {
    expect(shouldCache(200)).toBe(true);
    expect(shouldCache(206)).toBe(false);
  });
});

describe("modelFileUrls", () => {
  it("points at the ONNX graph and weights", () => {
    expect(modelFileUrls("/models/llama/onnxruntime-genai")).toEqual({
      onnx: "/models/llama/onnxruntime-genai/model.onnx",
      data: "/models/llama/onnxruntime-genai/model.onnx.data",
    });
  });
});
