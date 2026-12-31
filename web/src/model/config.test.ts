import { describe, expect, it, vi } from "vitest";
import {
  checkSessionLayout,
  loadModelConfig,
  readModelConfig,
  type ModelConfig,
  type TensorMeta,
} from "./config";

const llamaConfig = {
  hidden_size: 2048,
  num_attention_heads: 32,
  num_hidden_layers: 16,
  num_key_value_heads: 8,
  vocab_size: 128256,
  head_dim: 64,
};

const llamaFiles = {
  config: llamaConfig,
  generationConfig: { eos_token_id: [128001, 128008, 128009] },
  tokenizerConfig: { chat_template: "from tokenizer config" },
};

const llamaLayout: ModelConfig = {
  numLayers: 16,
  hiddenSize: 2048,
  numKeyValueHeads: 8,
  vocabSize: 128256,
  headDim: 64,
  eosTokenIds: [128001, 128008, 128009],
  chatTemplate: "from tokenizer config",
};

function sessionMeta(config: ModelConfig): {
  inputs: TensorMeta[];
  outputs: TensorMeta[];
} {
  const inputs: TensorMeta[] = [];
  for (let layer = 0; layer < config.numLayers; layer += 1) {
    inputs.push({
      name: `past_key_values.${layer}.key`,
      isTensor: true,
      shape: [1, config.numKeyValueHeads, "past_sequence_length", "kv_cache_dim"],
    });
  }
  return {
    inputs,
    outputs: [{ name: "logits", isTensor: true, shape: [1, "sequence_length", config.vocabSize] }],
  };
}

describe("readModelConfig", () => {
  it("reads Llama layout, EOS ids, and the tokenizer chat template", () => {
    expect(readModelConfig(llamaFiles)).toEqual(llamaLayout);
  });

  it("computes head dim when config.json omits it", () => {
    const files = {
      ...llamaFiles,
      config: {
        hidden_size: 960,
        num_attention_heads: 15,
        num_hidden_layers: 32,
        num_key_value_heads: 5,
        vocab_size: 49152,
      },
    };

    expect(readModelConfig(files).headDim).toBe(64);
  });

  it("reads a single EOS id", () => {
    const files = {
      ...llamaFiles,
      generationConfig: { eos_token_id: 2 },
    };

    expect(readModelConfig(files).eosTokenIds).toEqual([2]);
  });

  it("prefers chat_template.jinja over tokenizer_config.json", () => {
    const files = {
      ...llamaFiles,
      chatTemplateJinja: "from jinja file",
    };

    expect(readModelConfig(files).chatTemplate).toBe("from jinja file");
  });

  it("throws when the chat template is missing", () => {
    const files = {
      ...llamaFiles,
      tokenizerConfig: {},
    };

    expect(() => readModelConfig(files)).toThrow("Model files are missing a chat template.");
  });

  it("throws when a layout field is missing", () => {
    const files = {
      ...llamaFiles,
      config: { ...llamaConfig, num_hidden_layers: undefined },
    };

    expect(() => readModelConfig(files)).toThrow("config.json is missing num_hidden_layers.");
  });
});

describe("checkSessionLayout", () => {
  it("passes when the ONNX layout matches config.json", () => {
    const meta = sessionMeta(llamaLayout);

    expect(() => checkSessionLayout(llamaLayout, meta.inputs, meta.outputs)).not.toThrow();
  });

  it("throws when the ONNX layer count does not match", () => {
    const meta = sessionMeta({ ...llamaLayout, numLayers: 15 });

    expect(() => checkSessionLayout(llamaLayout, meta.inputs, meta.outputs)).toThrow(
      "config.json has 16 layers, ONNX has 15.",
    );
  });

  it("throws when a fixed ONNX dim does not match", () => {
    const meta = sessionMeta(llamaLayout);
    meta.inputs[0].shape = [1, 4, "past_sequence_length", "kv_cache_dim"];

    expect(() => checkSessionLayout(llamaLayout, meta.inputs, meta.outputs)).toThrow(
      "config.json has key value heads 8, ONNX has 4.",
    );
  });
});

describe("loadModelConfig", () => {
  it("reads the model files from the given folder", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith("/config.json")) {
        return jsonResponse(llamaConfig);
      }
      if (url.endsWith("/generation_config.json")) {
        return jsonResponse({ eos_token_id: [128001, 128008, 128009] });
      }
      if (url.endsWith("/tokenizer_config.json")) {
        return jsonResponse({ chat_template: "from tokenizer config" });
      }
      if (url.endsWith("/chat_template.jinja")) {
        return textResponse("from jinja file");
      }
      return missingResponse();
    });
    vi.stubGlobal("fetch", fetchMock);

    const config = await loadModelConfig("/models/llama");

    expect(config.chatTemplate).toBe("from jinja file");
    expect(config.numLayers).toBe(16);
    vi.unstubAllGlobals();
  });

  it("falls back to tokenizer_config.json when the jinja file is missing", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith("/chat_template.jinja")) {
        return missingResponse();
      }
      if (url.endsWith("/config.json")) {
        return jsonResponse(llamaConfig);
      }
      if (url.endsWith("/generation_config.json")) {
        return jsonResponse({ eos_token_id: [128001, 128008, 128009] });
      }
      return jsonResponse({ chat_template: "from tokenizer config" });
    });
    vi.stubGlobal("fetch", fetchMock);

    const config = await loadModelConfig("/models/llama");

    expect(config.chatTemplate).toBe("from tokenizer config");
    vi.unstubAllGlobals();
  });

  it("throws when a missing JSON file returns the HTML page", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith("/generation_config.json")) {
        return htmlResponse();
      }
      if (url.endsWith("/config.json")) {
        return jsonResponse(llamaConfig);
      }
      if (url.endsWith("/chat_template.jinja")) {
        return missingResponse();
      }
      return jsonResponse({ chat_template: "from tokenizer config" });
    });
    vi.stubGlobal("fetch", fetchMock);

    await expect(loadModelConfig("/models/llama")).rejects.toThrow(
      "Could not load generation_config.json",
    );
    vi.unstubAllGlobals();
  });

  it("falls back when a missing jinja file returns the HTML page", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith("/chat_template.jinja")) {
        return htmlResponse();
      }
      if (url.endsWith("/config.json")) {
        return jsonResponse(llamaConfig);
      }
      if (url.endsWith("/generation_config.json")) {
        return jsonResponse({ eos_token_id: [128001, 128008, 128009] });
      }
      return jsonResponse({ chat_template: "from tokenizer config" });
    });
    vi.stubGlobal("fetch", fetchMock);

    const config = await loadModelConfig("/models/qwen");

    expect(config.chatTemplate).toBe("from tokenizer config");
    vi.unstubAllGlobals();
  });
});

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}

function textResponse(body: string): Response {
  return new Response(body, { status: 200 });
}

function missingResponse(): Response {
  return new Response("missing", { status: 404 });
}

function htmlResponse(): Response {
  return new Response("<!doctype html><html></html>", {
    status: 200,
    headers: { "Content-Type": "text/html" },
  });
}
