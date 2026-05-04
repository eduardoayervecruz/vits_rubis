"""Korean text cleaner used by VITS preprocess.py and the dataloader.

Pipeline:
    1. Strip characters that are neither Hangul, ASCII letters/digits, nor
       allowed punctuation. Korean TTS models do not need emoji, etc.
    2. Apply g2pk to convert orthography to pronunciation.
    3. Decompose each Hangul syllable into Hangul Jamo (single Unicode
       chars per phonetic position).
    4. Filter to symbols present in the global symbol table — anything
       else would cause a KeyError in cleaned_text_to_sequence.
"""

import re

from .g2p import g2p
from .jamo_split import to_jamo_string

_ALLOWED_PUNCT = " .,!?-~…"
_KEEP_RE = re.compile(
    r"[^"
    r"가-힣"   # precomposed Hangul syllables
    r"ᄀ-ᇿ"   # Hangul Jamo (already-decomposed)
    r"ㄱ-ㆎ"   # compatibility jamo
    r"A-Za-z0-9"
    + re.escape(_ALLOWED_PUNCT)
    + r"]+"
)
_WS_RE = re.compile(r"\s+")


def _strip(text):
    text = _KEEP_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text)
    return text.strip()


def korean_cleaners(text):
    """Run the full Korean cleaning pipeline. Returns a single string of
    phonetic tokens, one Unicode codepoint per token."""
    text = _strip(text)
    if not text:
        return ""
    text = g2p(text)
    jamo_str = to_jamo_string(text)

    # Lazy import to avoid circulars during package init.
    from text.symbols import symbols
    valid = set(symbols)
    return "".join(c for c in jamo_str if c in valid)
