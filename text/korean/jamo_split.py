"""Decompose a Korean string into single-character Hangul Jamo tokens.

A precomposed Hangul syllable in U+AC00..U+D7A3 factors as

    code - 0xAC00 = 588 * chosung_idx + 28 * jungsung_idx + jongsung_idx

with chosung_idx in [0, 18], jungsung_idx in [0, 20], jongsung_idx in [0, 27]
(0 meaning no jongsung). We map each component directly to its Hangul Jamo
code point (chosung U+1100+, jungsung U+1161+, jongsung U+11A7+jong_idx),
producing a flat string of single-codepoint phonetic tokens.
"""

_HANGUL_BASE = 0xAC00
_HANGUL_LAST = 0xD7A3
_CHO_BASE = 0x1100
_JUNG_BASE = 0x1161
_JONG_BASE = 0x11A7  # so jong_idx 1 -> U+11A8


def split_syllable(ch):
    """Return (chosung, jungsung, jongsung_or_None) for one precomposed
    Hangul syllable, each as a single-character string. Returns None if
    `ch` is not a Hangul syllable.
    """
    code = ord(ch)
    if not (_HANGUL_BASE <= code <= _HANGUL_LAST):
        return None
    offset = code - _HANGUL_BASE
    cho = offset // 588
    jung = (offset % 588) // 28
    jong = offset % 28
    cho_t = chr(_CHO_BASE + cho)
    jung_t = chr(_JUNG_BASE + jung)
    jong_t = chr(_JONG_BASE + jong) if jong > 0 else None
    return cho_t, jung_t, jong_t


def to_jamo_string(text):
    """Walk a string and return a flat string of phonetic tokens.

    Hangul syllables are decomposed; non-Hangul characters pass through
    unchanged. The result is intended to be iterated character-by-character
    by cleaned_text_to_sequence — each character is one symbol.
    """
    out = []
    for ch in text:
        parts = split_syllable(ch)
        if parts is None:
            out.append(ch)
        else:
            cho, jung, jong = parts
            out.append(cho)
            out.append(jung)
            if jong is not None:
                out.append(jong)
    return "".join(out)
