"""Smash gate: print healthy ONNX answers, then mute one layer and reprint."""

from typing import Final

from transformer_smasher.internal.constants import SMASH_LAYER
from transformer_smasher.internal.load import load_tokenizer
from transformer_smasher.internal.models import DEFAULT_MODEL
from transformer_smasher.internal.onnx_decode import (
    greedy_onnx_answer,
    load_patched_session,
    read_eos_ids,
    session_num_layers,
    smash_numpy_dtype,
)
from transformer_smasher.internal.paths import base_dir, patched_onnx_dir
from transformer_smasher.internal.prompts import BASELINE_PROMPTS, SMASH_PROMPT
from transformer_smasher.internal.smash_feeds import (
    healthy_smash_feeds,
    mute_attn_layer,
)

_BANNER: Final[str] = "=" * 72
_RULE: Final[str] = "-" * 72


def _print_banner(title: str) -> None:
    print(_BANNER)
    print(title)
    print(_BANNER)
    print()


def _print_answer(*, prompt: str, answer: str) -> None:
    print(_RULE)
    print(f"Q: {prompt}")
    print(_RULE)
    print(answer)
    print()


def main() -> None:
    """Print the healthy baseline answers, then the smashed answer."""
    model = DEFAULT_MODEL
    weights = base_dir(model)
    tokenizer = load_tokenizer(weights, model.weights)
    session = load_patched_session(patched_onnx_dir(model))
    eos_ids = read_eos_ids(weights)
    healthy_feeds = healthy_smash_feeds(
        session_num_layers(session), smash_numpy_dtype(session)
    )
    smashed_feeds = mute_attn_layer(healthy_feeds, SMASH_LAYER)
    healthy_answers: dict[str, str] = {}

    _print_banner("Healthy")
    for prompt in BASELINE_PROMPTS:
        text = greedy_onnx_answer(session, tokenizer, prompt, eos_ids, healthy_feeds)
        healthy_answers[prompt] = text
        _print_answer(prompt=prompt, answer=text)

    healthy = healthy_answers[SMASH_PROMPT]
    smashed = greedy_onnx_answer(
        session, tokenizer, SMASH_PROMPT, eos_ids, smashed_feeds
    )
    _print_banner(f"Smash layer {SMASH_LAYER} attn_scale=0")
    _print_answer(prompt=SMASH_PROMPT, answer=smashed)

    _print_banner("Verdict")
    if healthy == smashed:
        raise SystemExit("Smash did not change the printed answer.")
    print("Smash changed the printed answer.")


if __name__ == "__main__":
    main()
