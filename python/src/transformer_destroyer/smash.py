"""Smash gate: print healthy ONNX answers, then mute one layer and reprint."""

from transformer_destroyer.internal.constants import (
    HEALTHY_ATTN_SCALE,
    SMASH_ATTN_SCALE,
    SMASH_LAYER,
)
from transformer_destroyer.internal.load import load_tokenizer
from transformer_destroyer.internal.onnx_decode import (
    greedy_onnx_answer,
    load_patched_session,
)
from transformer_destroyer.internal.prompts import BASELINE_PROMPTS, SMASH_PROMPT


def main() -> None:
    """Print the healthy baseline answers, then the smashed answer."""
    tokenizer = load_tokenizer()
    session = load_patched_session()
    healthy_answers: dict[str, str] = {}

    print("Healthy")
    for prompt in BASELINE_PROMPTS:
        text = greedy_onnx_answer(session, tokenizer, prompt, HEALTHY_ATTN_SCALE)
        healthy_answers[prompt] = text
        print(f"  Q: {prompt}")
        print(f"  A: {text}")
        print()

    healthy = healthy_answers[SMASH_PROMPT]
    smashed = greedy_onnx_answer(session, tokenizer, SMASH_PROMPT, SMASH_ATTN_SCALE)
    print(f"Smash layer {SMASH_LAYER} attn_scale=0")
    print(f"  Q: {SMASH_PROMPT}")
    print(f"  A: {smashed}")
    print()

    if healthy == smashed:
        raise SystemExit("Smash did not change the printed answer.")
    print("Smash changed the printed answer.")


if __name__ == "__main__":
    main()
