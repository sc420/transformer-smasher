"""Smash gate: print healthy ONNX answers, then mute one layer and reprint."""

import argparse
from typing import Final

from transformer_smasher.internal.constants import SMASH_LAYER
from transformer_smasher.internal.load import load_tokenizer
from transformer_smasher.internal.models import MODELS, ModelSpec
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
_MODEL_MARK: Final[str] = "🤖"
_PASS_MARK: Final[str] = "✅"
_FAIL_MARK: Final[str] = "❌"


def parse_args() -> argparse.Namespace:
    """Parse the print-smash command line. The command takes no model id."""
    parser = argparse.ArgumentParser(
        description="Print healthy ONNX answers, then mute layer 0 and reprint.",
    )
    return parser.parse_args()


def print_model_smash(model: ModelSpec) -> bool:
    """Print healthy and smashed answers for one model.

    Return True when smash changes the printed answer.
    """
    weights = base_dir(model)
    tokenizer = load_tokenizer(weights, model.weights)
    session = load_patched_session(patched_onnx_dir(model))
    eos_ids = read_eos_ids(weights)
    healthy_feeds = healthy_smash_feeds(
        session_num_layers(session), smash_numpy_dtype(session)
    )
    smashed_feeds = mute_attn_layer(healthy_feeds, SMASH_LAYER)
    healthy_answers: dict[str, str] = {}

    _print_banner(f"{_MODEL_MARK} {model.display_name}: Healthy")
    for prompt in BASELINE_PROMPTS:
        text = greedy_onnx_answer(
            session,
            tokenizer,
            prompt,
            eos_ids,
            healthy_feeds,
            config_dir=weights,
        )
        healthy_answers[prompt] = text
        _print_answer(prompt=prompt, answer=text)

    healthy = healthy_answers[SMASH_PROMPT]
    smashed = greedy_onnx_answer(
        session,
        tokenizer,
        SMASH_PROMPT,
        eos_ids,
        smashed_feeds,
        config_dir=weights,
    )
    _print_banner(
        f"{_MODEL_MARK} {model.display_name}: Smash layer {SMASH_LAYER} attn_scale=0"
    )
    _print_answer(prompt=SMASH_PROMPT, answer=smashed)

    passed = healthy != smashed
    _print_banner(f"{_MODEL_MARK} {model.display_name}: Verdict")
    if passed:
        print(f"{_PASS_MARK} Smash changed the printed answer.")
    else:
        print(f"{_FAIL_MARK} Smash did not change the printed answer.")
    return passed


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
    """Print the smash gate for every built-in model."""
    parse_args()
    failed: list[str] = []
    try:
        for model in MODELS:
            if not print_model_smash(model):
                failed.append(model.display_name)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error
    _print_banner("All models")
    if failed:
        joined = ", ".join(failed)
        print(f"{_FAIL_MARK} Smash did not change the printed answer for: {joined}.")
        raise SystemExit(f"Smash did not change the printed answer for: {joined}.")
    print(f"{_PASS_MARK} Smash changed the printed answer for every model.")


if __name__ == "__main__":
    main()
