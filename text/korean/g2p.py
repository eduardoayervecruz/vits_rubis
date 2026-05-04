"""Lazy g2pk wrapper.

g2pk loads sizable resources on instantiation; we keep a module-level
singleton so a long-running process (training, inference, preprocessing a
filelist) only pays that cost once.
"""

_g2p_instance = None


def _get_instance():
    global _g2p_instance
    if _g2p_instance is None:
        try:
            from g2pk import G2p
        except ImportError as e:
            raise ImportError(
                "korean_cleaners requires g2pk. Install with `pip install g2pk`."
            ) from e
        _g2p_instance = G2p()
    return _g2p_instance


def g2p(text):
    """Apply Korean grapheme-to-phoneme conversion. Returns a string."""
    return _get_instance()(text)
