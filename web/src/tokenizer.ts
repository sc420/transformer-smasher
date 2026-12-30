import { Template } from "@huggingface/jinja";
import { Tokenizer } from "@huggingface/tokenizers";
import type { ModelConfig } from "./model/config";
import { MODEL_DIRS } from "./model_source";

const MODEL_DIR = MODEL_DIRS.tokenizerDir;

export type ChatTokenizer = {
  encodePrompt: (prompt: string) => number[];
  decode: (ids: number[]) => string;
};

export function formatChatPrompt(
  chatTemplate: string,
  prompt: string,
  bosToken: string | null,
  eosToken: string | null,
): string {
  const template = new Template(chatTemplate);
  return template.render({
    messages: [{ role: "user", content: prompt }],
    add_generation_prompt: true,
    bos_token: bosToken,
    eos_token: eosToken,
  });
}

export async function loadTokenizer(config: ModelConfig): Promise<ChatTokenizer> {
  const tokenizerJson = await fetch(`${MODEL_DIR}/tokenizer.json`).then((res) => {
    if (!res.ok) {
      throw new Error("Could not load tokenizer.json");
    }
    return res.json();
  });
  const tokenizerConfig = await fetch(`${MODEL_DIR}/tokenizer_config.json`).then((res) => {
    if (!res.ok) {
      throw new Error("Could not load tokenizer_config.json");
    }
    return res.json();
  });
  const tokenizer = new Tokenizer(tokenizerJson, tokenizerConfig);
  const bosToken = tokenText(tokenizerConfig.bos_token);
  const eosToken = tokenText(tokenizerConfig.eos_token);
  return {
    encodePrompt(prompt: string): number[] {
      const text = formatChatPrompt(config.chatTemplate, prompt, bosToken, eosToken);
      return tokenizer.encode(text, { add_special_tokens: false }).ids;
    },
    decode(ids: number[]): string {
      return tokenizer.decode(ids, { skip_special_tokens: true }).trim();
    },
  };
}

function tokenText(value: unknown): string | null {
  if (value === null || value === undefined) {
    return null;
  }
  if (typeof value === "string") {
    return value;
  }
  throw new Error("tokenizer_config.json has an invalid special token.");
}
