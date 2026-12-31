export type ModelConfig = {
  numLayers: number;
  hiddenSize: number;
  numKeyValueHeads: number;
  vocabSize: number;
  headDim: number;
  eosTokenIds: number[];
  chatTemplate: string;
};

export type ModelFiles = {
  config: unknown;
  generationConfig: unknown;
  tokenizerConfig: unknown;
  chatTemplateJinja?: string | null;
};

export type TensorMeta = {
  name: string;
  isTensor: boolean;
  shape?: readonly (number | string)[];
};

export function readModelConfig(files: ModelFiles): ModelConfig {
  const config = asRecord(files.config, "config.json");
  const generation = asRecord(files.generationConfig, "generation_config.json");
  const tokenizerConfig = asRecord(files.tokenizerConfig, "tokenizer_config.json");
  const hiddenSize = requireInt(config, "hidden_size", "config.json");
  const numHeads = requireInt(config, "num_attention_heads", "config.json");
  return {
    numLayers: requireInt(config, "num_hidden_layers", "config.json"),
    hiddenSize,
    numKeyValueHeads: requireInt(config, "num_key_value_heads", "config.json"),
    vocabSize: requireInt(config, "vocab_size", "config.json"),
    headDim: readHeadDim(config, hiddenSize, numHeads),
    eosTokenIds: readEosTokenIds(generation.eos_token_id),
    chatTemplate: readChatTemplate(files.chatTemplateJinja, tokenizerConfig),
  };
}

export async function loadModelConfig(dir: string): Promise<ModelConfig> {
  const [config, generationConfig, tokenizerConfig, chatTemplateJinja] = await Promise.all([
    fetchModelJson(`${dir}/config.json`, "config.json"),
    fetchModelJson(`${dir}/generation_config.json`, "generation_config.json"),
    fetchModelJson(`${dir}/tokenizer_config.json`, "tokenizer_config.json"),
    fetchOptionalText(`${dir}/chat_template.jinja`),
  ]);
  return readModelConfig({
    config,
    generationConfig,
    tokenizerConfig,
    chatTemplateJinja,
  });
}

export function checkSessionLayout(
  config: ModelConfig,
  inputs: readonly TensorMeta[],
  outputs: readonly TensorMeta[],
): void {
  const pastKeys = inputs.filter(
    (item) => item.name.startsWith("past_key_values.") && item.name.endsWith(".key"),
  );
  if (pastKeys.length !== config.numLayers) {
    throw new Error(
      `config.json has ${config.numLayers} layers, ONNX has ${pastKeys.length}.`,
    );
  }
  const pastShape = tensorShape(pastKeys[0], "past_key_values.0.key");
  checkFixedDim(pastShape[1], config.numKeyValueHeads, "key value heads");
  checkFixedDim(pastShape[3], config.headDim, "head dim");
  const logits = outputs.find((item) => item.name === "logits");
  checkFixedDim(tensorShape(logits, "logits").at(-1), config.vocabSize, "vocab");
}

function readHeadDim(
  config: Record<string, unknown>,
  hiddenSize: number,
  numHeads: number,
): number {
  if (config.head_dim !== undefined) {
    return requireInt(config, "head_dim", "config.json");
  }
  if (hiddenSize % numHeads !== 0) {
    throw new Error("hidden_size must divide by num_attention_heads.");
  }
  return hiddenSize / numHeads;
}

function readEosTokenIds(value: unknown): number[] {
  if (typeof value === "number" && Number.isInteger(value)) {
    return [value];
  }
  if (Array.isArray(value) && value.length > 0 && value.every(isInt)) {
    return value;
  }
  throw new Error("generation_config.json is missing eos_token_id.");
}

function readChatTemplate(
  chatTemplateJinja: string | null | undefined,
  tokenizerConfig: Record<string, unknown>,
): string {
  if (typeof chatTemplateJinja === "string" && chatTemplateJinja.trim() !== "") {
    return chatTemplateJinja;
  }
  if (typeof tokenizerConfig.chat_template === "string" && tokenizerConfig.chat_template !== "") {
    return tokenizerConfig.chat_template;
  }
  throw new Error("Model files are missing a chat template.");
}

function asRecord(value: unknown, file: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error(`${file} must be a JSON object.`);
  }
  return value as Record<string, unknown>;
}

function requireInt(record: Record<string, unknown>, key: string, file: string): number {
  const value = record[key];
  if (!isInt(value) || value <= 0) {
    throw new Error(`${file} is missing ${key}.`);
  }
  return value;
}

function isInt(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value);
}

function tensorShape(
  meta: TensorMeta | undefined,
  name: string,
): readonly (number | string)[] {
  if (!meta || !meta.isTensor || !meta.shape) {
    throw new Error(`ONNX is missing ${name}.`);
  }
  return meta.shape;
}

function checkFixedDim(
  value: number | string | undefined,
  expected: number,
  label: string,
): void {
  if (typeof value !== "number") {
    return;
  }
  if (value !== expected) {
    throw new Error(`config.json has ${label} ${expected}, ONNX has ${value}.`);
  }
}

export async function fetchModelJson(url: string, name: string): Promise<unknown> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Could not load ${name}`);
  }
  const text = await res.text();
  // Vite serves index.html for a missing public file, with status 200.
  if (isHtmlFallback(res, text)) {
    throw new Error(`Could not load ${name}`);
  }
  return JSON.parse(text) as unknown;
}

async function fetchOptionalText(url: string): Promise<string | null> {
  const res = await fetch(url);
  if (res.status === 404) {
    return null;
  }
  if (!res.ok) {
    throw new Error("Could not load chat_template.jinja");
  }
  const text = await res.text();
  // Vite serves index.html for a missing public file, with status 200.
  if (isHtmlFallback(res, text)) {
    return null;
  }
  return text;
}

function isHtmlFallback(res: Response, text: string): boolean {
  const type = res.headers.get("Content-Type") ?? "";
  return type.includes("text/html") || text.trimStart().startsWith("<!");
}
