import { describe, expect, it } from "vitest";
import { requireModel } from "./model/model_list";
import { modelDirs } from "./model_source";

const llama = requireModel("llama-1b");
const qwen = requireModel("qwen2.5-1.5b");

describe("modelDirs", () => {
  it("loads Hugging Face files from the model Hub repo", () => {
    expect(modelDirs(llama, "hf")).toEqual({
      onnxDir: "https://huggingface.co/sc420/Llama-3.2-1B-smasher-onnx/resolve/main/onnxruntime-genai",
      tokenizerDir: "https://huggingface.co/sc420/Llama-3.2-1B-smasher-onnx/resolve/main",
    });
  });

  it("loads local files from the model folder", () => {
    expect(modelDirs(qwen, "local")).toEqual({
      onnxDir: "/models/Qwen2.5-1.5B-Instruct/onnxruntime-genai",
      tokenizerDir: "/models/Qwen2.5-1.5B-Instruct/huggingface",
    });
  });

  it("throws when the source is not hf or local", () => {
    expect(() => modelDirs(llama, "disk")).toThrow("VITE_MODEL_SOURCE must be hf or local, got disk");
  });
});
