import * as ort from "onnxruntime-web/webgpu";
import {
  checkSessionLayout,
  type ModelConfig,
} from "./model/config";
import {
  FINAL_NORM_INPUT,
  PACKED_SMASH_INPUTS,
  type SmashFeeds,
} from "./model/feeds";
import { lastTokenLogits, pickNextToken } from "./model/logits";
import { MODEL_DIRS } from "./model_source";
import type { ChatTokenizer } from "./tokenizer";

const MODEL_DIR = MODEL_DIRS.onnxDir;
export const MAX_NEW_TOKENS = 256;
export const ALL_TOKENS_BANNED = "All tokens banned";

export type PickOptions = {
  banned: Uint8Array;
  nthBest: number;
};

type DecodeOutputs = ort.InferenceSession.OnnxValueMapType;

export class SmashModel {
  private session: ort.InferenceSession | null = null;
  private config: ModelConfig | null = null;

  async load(config: ModelConfig, onStatus: (text: string) => void): Promise<void> {
    if (!navigator.gpu) {
      throw new Error("WebGPU is not available in this browser.");
    }
    onStatus("Loading ONNX on WebGPU...");
    this.session = await ort.InferenceSession.create(`${MODEL_DIR}/model.onnx`, {
      executionProviders: ["webgpu"],
      externalData: [{ path: "model.onnx.data", data: `${MODEL_DIR}/model.onnx.data` }],
      preferredOutputLocation: gpuCacheOutputs(config.numLayers),
    });
    checkSessionLayout(config, this.session.inputMetadata, this.session.outputMetadata);
    this.config = config;
    onStatus("Model ready.");
  }

  async generate(
    tokenizer: ChatTokenizer,
    prompt: string,
    smash: SmashFeeds,
    pick: PickOptions,
    onToken: (text: string, tokens: number) => void,
    maxNewTokens = MAX_NEW_TOKENS,
  ): Promise<string> {
    const { session, config } = this.requireLoaded();
    const eosTokenIds = new Set(config.eosTokenIds);
    const smashInputs = smashTensors(smash);
    const generated: number[] = [];
    let past = emptyPast(config);
    let ids = tokenizer.encodePrompt(prompt);

    try {
      for (let step = 0; step < maxNewTokens; step += 1) {
        const outputs = await runDecodeStep(session, ids, past, smashInputs);
        const nextId = pickGeneratedId(outputs, pick);
        past = takePresentAsPast(past, outputs, config.numLayers);

        if (nextId === null) {
          onToken(ALL_TOKENS_BANNED, generated.length);
          return ALL_TOKENS_BANNED;
        }
        if (eosTokenIds.has(nextId)) {
          break;
        }

        generated.push(nextId);
        ids = [nextId];
        onToken(tokenizer.decode(generated), generated.length);
      }
      return tokenizer.decode(generated);
    } finally {
      disposeTensors(past);
      disposeTensors(smashInputs);
    }
  }

  private requireLoaded(): {
    session: ort.InferenceSession;
    config: ModelConfig;
  } {
    if (!this.session || !this.config) {
      throw new Error("Model is not loaded.");
    }
    return { session: this.session, config: this.config };
  }
}

function gpuCacheOutputs(numLayers: number): Record<string, "cpu" | "gpu-buffer"> {
  const locations: Record<string, "cpu" | "gpu-buffer"> = { logits: "cpu" };
  for (let layer = 0; layer < numLayers; layer += 1) {
    locations[`present.${layer}.key`] = "gpu-buffer";
    locations[`present.${layer}.value`] = "gpu-buffer";
  }
  return locations;
}

function emptyPast(config: ModelConfig): Record<string, ort.Tensor> {
  const past: Record<string, ort.Tensor> = {};
  const empty = new Float32Array(0);
  for (let layer = 0; layer < config.numLayers; layer += 1) {
    past[`past_key_values.${layer}.key`] = new ort.Tensor("float32", empty, [
      1,
      config.numKeyValueHeads,
      0,
      config.headDim,
    ]);
    past[`past_key_values.${layer}.value`] = new ort.Tensor("float32", empty, [
      1,
      config.numKeyValueHeads,
      0,
      config.headDim,
    ]);
  }
  return past;
}

async function runDecodeStep(
  session: ort.InferenceSession,
  ids: number[],
  past: Record<string, ort.Tensor>,
  smashInputs: Record<string, ort.Tensor>,
): Promise<DecodeOutputs> {
  const total = pastLength(past) + ids.length;
  const inputIds = int64Tensor(ids, [1, ids.length]);
  const attentionMask = int64Tensor(Array.from({ length: total }, () => 1), [1, total]);
  const outputs = await session.run({
    input_ids: inputIds,
    attention_mask: attentionMask,
    ...smashInputs,
    ...past,
  });
  inputIds.dispose();
  attentionMask.dispose();
  return outputs;
}

function pickGeneratedId(outputs: DecodeOutputs, pick: PickOptions): number | null {
  const lastLogits = lastTokenLogits({
    data: outputs.logits.data as Float32Array,
    dims: outputs.logits.dims,
  });
  const nextId = pickNextToken(lastLogits, pick.banned, pick.nthBest);
  outputs.logits.dispose();
  return nextId;
}

function takePresentAsPast(
  past: Record<string, ort.Tensor>,
  outputs: DecodeOutputs,
  numLayers: number,
): Record<string, ort.Tensor> {
  const nextPast = presentToPast(outputs, numLayers);
  disposeTensors(past);
  return nextPast;
}

function presentToPast(
  outputs: DecodeOutputs,
  numLayers: number,
): Record<string, ort.Tensor> {
  const past: Record<string, ort.Tensor> = {};
  for (let layer = 0; layer < numLayers; layer += 1) {
    past[`past_key_values.${layer}.key`] = outputs[`present.${layer}.key`];
    past[`past_key_values.${layer}.value`] = outputs[`present.${layer}.value`];
  }
  return past;
}

function int64Tensor(values: number[], dims: number[]): ort.Tensor {
  return new ort.Tensor(
    "int64",
    BigInt64Array.from(values.map((value) => BigInt(value))),
    dims,
  );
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
