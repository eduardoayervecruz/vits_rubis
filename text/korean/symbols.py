"""Korean phonetic symbol inventory for VITS.

We use the Hangul Jamo block (U+1100..U+11FF), not compatibility jamo
(U+3131..U+318E). The Hangul Jamo block has *separate code points* for
chosung (initial), jungsung (medial), and jongsung (final) consonants —
even when they share the same printed glyph. This lets every phonetic
position be represented by a single Unicode character, so the symbol set
is iterable character-by-character (matching VITS' default
cleaned_text_to_sequence). No "_E" suffix or other multi-character token
trickery is required.

Index mappings used by the syllable formula in jamo_split.py:

    chosung_idx  in [0, 18]  -> U+1100 + idx          (19 symbols)
    jungsung_idx in [0, 20]  -> U+1161 + idx          (21 symbols)
    jongsung_idx in [1, 27]  -> U+11A7 + idx          (27 symbols, 0 = none)
"""

CHOSUNG = [chr(0x1100 + i) for i in range(19)]
JUNGSUNG = [chr(0x1161 + i) for i in range(21)]
JONGSUNG = [chr(0x11A7 + i) for i in range(1, 28)]  # 1..27 inclusive

# Pad must remain at index 0 across the whole vocabulary.
KOREAN_PAD = "_"
KOREAN_PUNCT = list(" .,!?-~…")

KOREAN_SYMBOLS = (
    [KOREAN_PAD]
    + KOREAN_PUNCT
    + CHOSUNG
    + JUNGSUNG
    + JONGSUNG
)
