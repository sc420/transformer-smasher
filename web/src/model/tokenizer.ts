import { Template } from "@huggingface/jinja";
import { Tokenizer } from "@huggingface/tokenizers";
import { fetchModelJson, type ModelConfig } from "./config";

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

export type PromptSmash = {
  splitChars: boolean;
  reverseTokens: boolean;
};

export const HEALTHY_PROMPT: PromptSmash = {
  splitChars: false,
  reverseTokens: false,
};

export type ChatTokenizer = {
  encodePrompt: (prompt: string, smash?: PromptSmash) => number[];
  decode: (ids: number[]) => string;
  banLists: BanLists;
};

export async function loadTokenizer(
  config: ModelConfig,
  dir: string,
): Promise<ChatTokenizer> {
  const tokenizerJson = await fetchModelJson(`${dir}/tokenizer.json`, "tokenizer.json");
  const tokenizerConfig = await fetchModelJson(
    `${dir}/tokenizer_config.json`,
    "tokenizer_config.json",
  );
  const tokenizer = new Tokenizer(tokenizerJson as object, tokenizerConfig as object);
  const configRecord = tokenizerConfig as { bos_token?: unknown; eos_token?: unknown };
  const bosToken = tokenText(configRecord.bos_token);
  const eosToken = tokenText(configRecord.eos_token);
  return {
    encodePrompt(prompt: string, smash: PromptSmash = HEALTHY_PROMPT): number[] {
      return encodeChatPrompt(
        config.chatTemplate,
        prompt,
        bosToken,
        eosToken,
        (text) => tokenizer.encode(text, { add_special_tokens: false }).ids,
        smash,
      );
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

export function encodeChatPrompt(
  chatTemplate: string,
  prompt: string,
  bosToken: string | null,
  eosToken: string | null,
  encode: (text: string) => number[],
  smash: PromptSmash = HEALTHY_PROMPT,
): number[] {
  const rendered = formatChatPrompt(chatTemplate, prompt, bosToken, eosToken);
  if (!smash.splitChars && !smash.reverseTokens) {
    return encode(rendered);
  }
  const content = promptSpan(rendered, prompt);
  const start = rendered.indexOf(content);
  const prefix = rendered.slice(0, start);
  const suffix = rendered.slice(start + content.length);
  return [
    ...encode(prefix),
    ...smashUserIds(content, rendered, prefix, suffix, encode, smash),
    ...encode(suffix),
  ];
}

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

function promptSpan(rendered: string, prompt: string): string {
  const trimmed = prompt.trim();
  if (trimmed !== "" && rendered.includes(trimmed)) {
    return trimmed;
  }
  if (prompt !== "" && rendered.includes(prompt)) {
    return prompt;
  }
  throw new Error("Chat template is missing the user prompt.");
}

function smashUserIds(
  content: string,
  rendered: string,
  prefix: string,
  suffix: string,
  encode: (text: string) => number[],
  smash: PromptSmash,
): number[] {
  const ids = smash.splitChars
    ? splitCharIds(content, encode)
    : userIdsFromChat(rendered, prefix, suffix, content, encode);
  return smash.reverseTokens ? ids.slice().reverse() : ids;
}

function splitCharIds(
  content: string,
  encode: (text: string) => number[],
): number[] {
  const ids: number[] = [];
  for (const char of Array.from(content)) {
    ids.push(...encode(char));
  }
  return ids;
}

function userIdsFromChat(
  rendered: string,
  prefix: string,
  suffix: string,
  content: string,
  encode: (text: string) => number[],
): number[] {
  const full = encode(rendered);
  const prefixIds = encode(prefix);
  const suffixIds = encode(suffix);
  const end = full.length - suffixIds.length;
  if (
    hasPrefix(full, prefixIds) &&
    hasSuffix(full, suffixIds) &&
    prefixIds.length <= end
  ) {
    return full.slice(prefixIds.length, end);
  }
  return encode(content);
}

function hasPrefix(ids: readonly number[], prefix: readonly number[]): boolean {
  return prefix.every((id, index) => ids[index] === id);
}

function hasSuffix(ids: readonly number[], suffix: readonly number[]): boolean {
  const start = ids.length - suffix.length;
  return start >= 0 && suffix.every((id, index) => ids[start + index] === id);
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
