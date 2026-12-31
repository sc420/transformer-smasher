import { Template } from "@huggingface/jinja";
import { Tokenizer } from "@huggingface/tokenizers";
import type { ModelConfig } from "./model/config";
import { MODEL_DIRS } from "./model_source";

const MODEL_DIR = MODEL_DIRS.tokenizerDir;
const DIGITS = "0123456789";
const VOWELS = /[aeiou]/i;
const PUNCT = /\p{P}/u;

export type BanLists = {
  digits: number[];
  vowels: number[];
  punct: number[];
  spaces: number[];
  nonAscii: number[];
  texts: string[];
};

export type BanFlags = {
  eos: boolean;
  digits: boolean;
  vowels: boolean;
  punct: boolean;
  spaces: boolean;
  nonAscii: boolean;
  words: string;
};

export type ChatTokenizer = {
  encodePrompt: (prompt: string) => number[];
  decode: (ids: number[]) => string;
  banLists: BanLists;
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

export function buildBanLists(
  decodeToken: (id: number) => string,
  vocabSize: number,
): BanLists {
  const lists: BanLists = {
    digits: [],
    vowels: [],
    punct: [],
    spaces: [],
    nonAscii: [],
    texts: [],
  };
  for (let id = 0; id < vocabSize; id += 1) {
    const text = decodeToken(id);
    lists.texts.push(text);
    if (hasAny(text, DIGITS)) {
      lists.digits.push(id);
    }
    if (VOWELS.test(text)) {
      lists.vowels.push(id);
    }
    if (PUNCT.test(text)) {
      lists.punct.push(id);
    }
    if (hasSpace(text)) {
      lists.spaces.push(id);
    }
    if (hasNonAscii(text)) {
      lists.nonAscii.push(id);
    }
  }
  return lists;
}

export function banWords(words: string): string[] {
  return words
    .split(",")
    .map((word) => word.trim())
    .filter((word) => word !== "");
}

export function bannedTokenIds(
  lists: BanLists,
  bans: BanFlags,
  eosTokenIds: readonly number[],
): Uint8Array {
  const banned = new Uint8Array(lists.texts.length);
  if (bans.eos) {
    markBanned(banned, eosTokenIds);
  }
  markIf(banned, bans.digits, lists.digits);
  markIf(banned, bans.vowels, lists.vowels);
  markIf(banned, bans.punct, lists.punct);
  markIf(banned, bans.spaces, lists.spaces);
  markIf(banned, bans.nonAscii, lists.nonAscii);
  const words = banWords(bans.words).map((word) => word.toLowerCase());
  if (words.length === 0) {
    return banned;
  }
  for (let id = 0; id < lists.texts.length; id += 1) {
    const text = lists.texts[id].toLowerCase();
    if (words.some((word) => text.includes(word))) {
      banned[id] = 1;
    }
  }
  return banned;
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
    banLists: buildBanLists(
      (id) => tokenizer.decode([id], { skip_special_tokens: false }),
      config.vocabSize,
    ),
  };
}

function markIf(banned: Uint8Array, on: boolean, ids: readonly number[]): void {
  if (!on) {
    return;
  }
  markBanned(banned, ids);
}

function markBanned(banned: Uint8Array, ids: readonly number[]): void {
  for (const id of ids) {
    if (id >= 0 && id < banned.length) {
      banned[id] = 1;
    }
  }
}

function hasAny(text: string, chars: string): boolean {
  for (const char of text) {
    if (chars.includes(char)) {
      return true;
    }
  }
  return false;
}

function hasSpace(text: string): boolean {
  for (const char of text) {
    if (char.trim() === "") {
      return true;
    }
  }
  return false;
}

function hasNonAscii(text: string): boolean {
  for (const char of text) {
    if (char.charCodeAt(0) > 127) {
      return true;
    }
  }
  return false;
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
