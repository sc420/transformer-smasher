import * as ort from "onnxruntime-web/webgpu";
import {
  FINAL_NORM_INPUT,
  PACKED_SMASH_INPUTS,
  type SmashFeeds,
} from "./model/feeds";
import { lastTokenLogits, pickNextToken } from "./model/logits";
import { MODEL_DIRS } from "./model_source";
import type { ChatTokenizer } from "./tokenizer";

const MODEL_DIR = MODEL_DIRS.onnxDir;
export const NUM_LAYERS = 16;
const NUM_KV_HEADS = 8;
const HEAD_DIM = 64;
export const MAX_NEW_TOKENS = 256;
const EOS_IDS = new Set([128001, 128008, 128009]);
const NO_BANNED_TOKENS = new Set<number>();
const HEALTHY_NTH_BEST = 1;
export const ALL_TOKENS_BANNED = "All tokens banned";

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

function disposeTensors(tensors: Record<string, ort.Tensor>): void {
  for (const tensor of Object.values(tensors)) {
    tensor.dispose();
  }
}

function pastLength(past: Record<string, ort.Tensor>): number {
  return past["past_key_values.0.key"].dims[2];
}

function smashTensors(feeds: SmashFeeds): Record<string, ort.Tensor> {
  const tensors: Record<string, ort.Tensor> = {};
  for (const name of PACKED_SMASH_INPUTS) {
    tensors[name] = new ort.Tensor("float32", feeds[name], [feeds[name].length]);
  }
  tensors[FINAL_NORM_INPUT] = new ort.Tensor("float32", feeds.final_norm, []);
  return tensors;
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
    smash: SmashFeeds,
    onToken: (text: string) => void,
  ): Promise<string> {
    if (!this.session) {
      throw new Error("Model is not loaded.");
    }
    const promptIds = tokenizer.encodePrompt(prompt);
    const generated: number[] = [];
    const smashInputs = smashTensors(smash);
    let past = emptyPast();
    let ids = promptIds;
    try {
      for (let step = 0; step < MAX_NEW_TOKENS; step += 1) {
        const total = pastLength(past) + ids.length;
        const inputIds = new ort.Tensor(
          "int64",
          BigInt64Array.from(ids.map((id) => BigInt(id))),
          [1, ids.length],
        );
        const attentionMask = new ort.Tensor(
          "int64",
          BigInt64Array.from(Array.from({ length: total }, () => 1n)),
          [1, total],
        );
        const outputs = await this.session.run({
          input_ids: inputIds,
          attention_mask: attentionMask,
          ...smashInputs,
          ...past,
        });
        inputIds.dispose();
        attentionMask.dispose();
        const lastLogits = lastTokenLogits({
          data: outputs.logits.data as Float32Array,
          dims: outputs.logits.dims,
        });
        const nextId = pickNextToken(lastLogits, NO_BANNED_TOKENS, HEALTHY_NTH_BEST);
        outputs.logits.dispose();
        const nextPast = presentToPast(outputs);
        disposeTensors(past);
        past = nextPast;
        if (nextId === null) {
          onToken(ALL_TOKENS_BANNED);
          return ALL_TOKENS_BANNED;
        }
        if (EOS_IDS.has(nextId)) {
          break;
        }
        generated.push(nextId);
        ids = [nextId];
        onToken(tokenizer.decode(generated));
      }
      return tokenizer.decode(generated);
    } finally {
      disposeTensors(past);
      disposeTensors(smashInputs);
    }
  }
}
