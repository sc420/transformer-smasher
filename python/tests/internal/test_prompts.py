from transformer_destroyer.internal.prompts import BASELINE_PROMPTS, SMASH_PROMPT


def test_smash_prompt_is_a_baseline_question() -> None:
    assert SMASH_PROMPT in BASELINE_PROMPTS
