import { Tokenizer } from "@huggingface/tokenizers";
import { MODEL_DIRS } from "./model_source";

const MODEL_DIR = MODEL_DIRS.tokenizerDir;

export type ChatTokenizer = {
  encodePrompt: (prompt: string) => number[];
  decode: (ids: number[]) => string;
};

function llamaDate(now: Date): string {
  const months = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
  ];
  return `${now.getDate()} ${months[now.getMonth()]} ${now.getFullYear()}`;
}

// Llama 3.2 Instruct chat template. Keep this in sync with models/base/Llama-3.2-1B-Instruct.
export function formatInstructPrompt(prompt: string, now: Date = new Date()): string {
  return [
    "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n",
    "Cutting Knowledge Date: December 2023\n",
    `Today Date: ${llamaDate(now)}\n\n`,
    "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n",
    `${prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n`,
  ].join("");
}

export async function loadTokenizer(): Promise<ChatTokenizer> {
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
  return {
    encodePrompt(prompt: string): number[] {
      return tokenizer.encode(formatInstructPrompt(prompt), { add_special_tokens: false }).ids;
    },
    decode(ids: number[]): string {
      return tokenizer.decode(ids, { skip_special_tokens: true }).trim();
    },
  };
}
