import { describe, expect, it } from "vitest";
import {
  banWords,
  bannedTokenIds,
  buildBanLists,
  encodeChatPrompt,
  formatChatPrompt,
} from "./tokenizer";

const llamaTemplate = [
  "{{- bos_token }}",
  "{%- for message in messages %}",
  "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'+ message['content'] | trim + '<|eot_id|>' }}",
  "{%- endfor %}",
  "{%- if add_generation_prompt %}",
  "{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}",
  "{%- endif %}",
].join("");

const smolTemplate = [
  "{% for message in messages %}",
  "{% if loop.first and messages[0]['role'] != 'system' %}",
  "{{ '<|im_start|>system\\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\\n' }}",
  "{% endif %}",
  "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}",
  "{% endfor %}",
  "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}",
].join("");

const qwenTemplate = [
  "{%- if messages[0]['role'] == 'system' %}",
  "{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}",
  "{%- else %}",
  "{{- '<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\\n' }}",
  "{%- endif %}",
  "{%- for message in messages %}",
  "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}",
  "{%- endfor %}",
  "{%- if add_generation_prompt %}",
  "{{- '<|im_start|>assistant\\n' }}",
  "{%- endif %}",
].join("");

describe("formatChatPrompt", () => {
  it("wraps the user prompt and adds the assistant header", () => {
    const text = formatChatPrompt(
      llamaTemplate,
      "What does 1 + 1 equal?",
      "<|begin_of_text|>",
      "<|eot_id|>",
    );

    expect(text).toBe(
      "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nWhat does 1 + 1 equal?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
    );
  });

  it("renders the SmolLM2 chat template with the default system line", () => {
    const text = formatChatPrompt(
      smolTemplate,
      "What does 1 + 1 equal?",
      "<|im_start|>",
      "<|im_end|>",
    );

    expect(text).toBe(
      "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nWhat does 1 + 1 equal?<|im_end|>\n<|im_start|>assistant\n",
    );
  });

  it("renders the Qwen chat template when bos_token is missing", () => {
    const text = formatChatPrompt(
      qwenTemplate,
      "What does 1 + 1 equal?",
      null,
      "<|im_end|>",
    );

    expect(text).toBe(
      "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat does 1 + 1 equal?<|im_end|>\n<|im_start|>assistant\n",
    );
  });
});

describe("encodeChatPrompt", () => {
  it("encodes the full chat string when tokenizer smash is off", () => {
    const ids = encodeChatPrompt(
      llamaTemplate,
      "Hi",
      "<|begin_of_text|>",
      "<|eot_id|>",
      encodeChars,
    );

    expect(ids).toEqual(encodeChars(formatChatPrompt(llamaTemplate, "Hi", "<|begin_of_text|>", "<|eot_id|>")));
  });

  it("reverses only the user prompt tokens", () => {
    const healthy = encodeChatPrompt(
      llamaTemplate,
      "Hi",
      "<|begin_of_text|>",
      "<|eot_id|>",
      encodeChars,
    );
    const smashed = encodeChatPrompt(
      llamaTemplate,
      "Hi",
      "<|begin_of_text|>",
      "<|eot_id|>",
      encodeChars,
      { splitChars: false, reverseTokens: true },
    );
    const user = encodeChars("Hi");
    const start = indexOfSlice(healthy, user);

    expect(smashed.slice(0, start)).toEqual(healthy.slice(0, start));
    expect(smashed.slice(start, start + user.length)).toEqual([...user].reverse());
    expect(smashed.slice(start + user.length)).toEqual(healthy.slice(start + user.length));
  });

  it("splits prompt characters first, then reverses", () => {
    const smashed = encodeChatPrompt(
      llamaTemplate,
      "Hi",
      "<|begin_of_text|>",
      "<|eot_id|>",
      encodeChars,
      { splitChars: true, reverseTokens: true },
    );
    const chars = [...encodeChars("H"), ...encodeChars("i")].reverse();
    const start = indexOfSlice(smashed, chars);

    expect(start).toBeGreaterThan(0);
    expect(smashed.slice(start, start + chars.length)).toEqual(chars);
  });
});

describe("buildBanLists", () => {
  it("marks charset hits from decoded token text", () => {
    const lists = buildBanLists((id) => ["2", "A", "-", " hi", "猫", "，"][id], 6);

    expect(lists.digits).toEqual([0]);
    expect(lists.vowels).toEqual([1, 3]);
    expect(lists.punct).toEqual([2, 5]);
    expect(lists.spaces).toEqual([3]);
    expect(lists.nonAscii).toEqual([4, 5]);
  });
});

describe("banWords", () => {
  it("splits comma-separated words and drops blanks", () => {
    expect(banWords(" purple, , two ")).toEqual(["purple", "two"]);
  });
});

describe("bannedTokenIds", () => {
  it("unions active bans, EOS ids, and custom words", () => {
    const lists = buildBanLists((id) => ["2", "Purple", "two"][id], 3);

    const banned = bannedTokenIds(
      lists,
      {
        eos: true,
        digits: true,
        vowels: false,
        punct: false,
        spaces: false,
        nonAscii: false,
        words: "purple, two",
      },
      [2],
    );

    expect(bannedIds(banned)).toEqual([0, 1, 2]);
  });
});

function encodeChars(text: string): number[] {
  return Array.from(text).map((char) => char.charCodeAt(0));
}

function indexOfSlice(ids: readonly number[], slice: readonly number[]): number {
  for (let start = 0; start <= ids.length - slice.length; start += 1) {
    if (slice.every((id, index) => ids[start + index] === id)) {
      return start;
    }
  }
  return -1;
}

function bannedIds(banned: Uint8Array): number[] {
  const ids: number[] = [];
  for (let id = 0; id < banned.length; id += 1) {
    if (banned[id]) {
      ids.push(id);
    }
  }
  return ids;
}
