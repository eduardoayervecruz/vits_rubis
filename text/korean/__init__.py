"""Korean phonetic frontend for VITS.

Public surface:
    KOREAN_SYMBOLS  -- the phonetic inventory used by Korean training.
    korean_cleaners -- the cleaner registered in text.cleaners and named
                       from a config's "text_cleaners" list.
    to_jamo_string  -- low-level decomposition (no g2p). Useful for tests.
"""

from .symbols import KOREAN_SYMBOLS, CHOSUNG, JUNGSUNG, JONGSUNG
from .cleaners import korean_cleaners
from .jamo_split import to_jamo_string, split_syllable

__all__ = [
    "KOREAN_SYMBOLS",
    "CHOSUNG",
    "JUNGSUNG",
    "JONGSUNG",
    "korean_cleaners",
    "to_jamo_string",
    "split_syllable",
]
