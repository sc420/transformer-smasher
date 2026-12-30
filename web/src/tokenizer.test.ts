import { describe, expect, it } from "vitest";
import { formatChatPrompt } from "./tokenizer";

const llamaTemplate = [
  "{{- bos_token }}",
  "{%- for message in messages %}",
  "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'+ message['content'] | trim + '<|eot_id|>' }}",
  "{%- endfor %}",
  "{%- if add_generation_prompt %}",
  "{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}",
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
});
