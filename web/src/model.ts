import * as ort from "onnxruntime-web/webgpu";
import { MODEL_DIRS } from "./model_source";
import type { ChatTokenizer } from "./tokenizer";

const MODEL_DIR = MODEL_DIRS.onnxDir;
const NUM_LAYERS = 16;
const NUM_KV_HEADS = 8;
const HEAD_DIM = 64;
const MAX_NEW_TOKENS = 64;
const EOS_IDS = new Set([128001, 128008, 128009]);

function gpuCacheOutputs(): Record<string, "cpu" | "gpu-buffer"> {
  const locations: Record<string, "cpu" | "gpu-buffer"> = { logits: "cpu" };
  for (let layer = 0; layer < NUM_LAYERS; layer += 1) {
    locations[`present.${layer}.key`] = "gpu-buffer";
    locations[`present.${layer}.value`] = "gpu-buffer";
  }
  return locations;
}

function emptyPast(): Record<string, ort.Tensor> {
  const past: Record<string, ort.Tensor> = {};
  const empty = new Float32Array(0);
  for (let layer = 0; layer < NUM_LAYERS; layer += 1) {
    past[`past_key_values.${layer}.key`] = new ort.Tensor("float32", empty, [
      1,
      NUM_KV_HEADS,
      0,
      HEAD_DIM,
    ]);
    past[`past_key_values.${layer}.value`] = new ort.Tensor("float32", empty, [
      1,
      NUM_KV_HEADS,
      0,
      HEAD_DIM,
    ]);
  }
  return past;
}

function presentToPast(outputs: ort.InferenceSession.OnnxValueMapType): Record<string, ort.Tensor> {
  const past: Record<string, ort.Tensor> = {};
  for (let layer = 0; layer < NUM_LAYERS; layer += 1) {
    past[`past_key_values.${layer}.key`] = outputs[`present.${layer}.key`];
    past[`past_key_values.${layer}.value`] = outputs[`present.${layer}.value`];
  }
  return past;
}

function disposePast(past: Record<string, ort.Tensor>): void {
  for (const tensor of Object.values(past)) {
    tensor.dispose();
  }
}

function argmaxLastLogits(logits: ort.Tensor): number {
  const vocab = logits.dims[logits.dims.length - 1];
  const seq = logits.dims[logits.dims.length - 2];
  const data = logits.data as Float32Array;
  const offset = (seq - 1) * vocab;
  let best = 0;
  let bestValue = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < vocab; i += 1) {
    if (data[offset + i] > bestValue) {
      bestValue = data[offset + i];
      best = i;
    }
  }
  return best;
}

export class SmashModel {
  private session: ort.InferenceSession | null = null;

  async load(onStatus: (text: string) => void): Promise<void> {
    if (!navigator.gpu) {
      throw new Error("WebGPU is not available in this browser.");
    }
    onStatus("Loading ONNX on WebGPU...");
    this.session = await ort.InferenceSession.create(`${MODEL_DIR}/model.onnx`, {
      executionProviders: ["webgpu"],
      externalData: [{ path: "model.onnx.data", data: `${MODEL_DIR}/model.onnx.data` }],
      preferredOutputLocation: gpuCacheOutputs(),
    });
    onStatus("Model ready.");
  }

  async generate(
    tokenizer: ChatTokenizer,
    prompt: string,
    attnScale: number,
    onToken: (text: string) => void,
  ): Promise<string> {
    if (!this.session) {
      throw new Error("Model is not loaded.");
    }
    const promptIds = tokenizer.encodePrompt(prompt);
    const generated: number[] = [];
    let past = emptyPast();
    let ids = promptIds;
    for (let step = 0; step < MAX_NEW_TOKENS; step += 1) {
      const pastLen = past["past_key_values.0.key"].dims[2];
      const total = pastLen + ids.length;
      const feeds: Record<string, ort.Tensor> = {
        input_ids: new ort.Tensor(
          "int64",
          BigInt64Array.from(ids.map((id) => BigInt(id))),
          [1, ids.length],
        ),
        attention_mask: new ort.Tensor(
          "int64",
          BigInt64Array.from(Array.from({ length: total }, () => 1n)),
          [1, total],
        ),
        attn_scale: new ort.Tensor("float32", Float32Array.from([attnScale]), []),
        ...past,
      };
      const outputs = await this.session.run(feeds);
      const nextId = argmaxLastLogits(outputs.logits);
      outputs.logits.dispose();
      const nextPast = presentToPast(outputs);
      disposePast(past);
      past = nextPast;
      if (EOS_IDS.has(nextId)) {
        break;
      }
      generated.push(nextId);
      ids = [nextId];
      onToken(tokenizer.decode(generated));
    }
    disposePast(past);
    return tokenizer.decode(generated);
  }
}
