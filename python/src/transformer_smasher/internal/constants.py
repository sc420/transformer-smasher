"""Shared prototype constants."""

from typing import Final

MODEL_ID: Final[str] = "unsloth/Llama-3.2-1B-Instruct"
MODEL_DIR_NAME: Final[str] = "Llama-3.2-1B-Instruct"
MAX_NEW_TOKENS: Final[int] = 128
SMASH_LAYER: Final[int] = 0
HEALTHY_ATTN_SCALE: Final[float] = 1.0
SMASH_ATTN_SCALE: Final[float] = 0.0
HEAD_DIM: Final[int] = 64
EOS_IDS: Final[frozenset[int]] = frozenset({128001, 128008, 128009})
