"""Baseline prompts from the product spec."""

from typing import Final

BASELINE_PROMPTS: Final[tuple[str, ...]] = (
    "What does 1 + 1 equal?",
    "What is the color of a red apple?",
    "In this story, grass is purple and the sky is green. What color is grass here?",
    "Tom is taller than Amy. Amy is taller than Ken. Who is the shortest?",
    "A farmer has 15 sheep. All but 8 run away. How many are left?",
)

SMASH_PROMPT: Final[str] = BASELINE_PROMPTS[2]
