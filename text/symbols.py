""" from https://github.com/keithito/tacotron """

'''
Defines the set of symbols used in text input to the model.
'''
_pad        = '_'
_punctuation = ';:,.!?¡¿—…"«»“” '
_letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
_letters_ipa = "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"


# Export all symbols:
symbols = [_pad] + list(_punctuation) + list(_letters) + list(_letters_ipa)

# Append Korean Hangul Jamo symbols (chosung, jungsung, jongsung). These are
# single Unicode code points each so the per-character iteration in
# cleaned_text_to_sequence works unchanged. We append rather than replace so
# existing English/IPA symbol indices remain stable for any pretrained
# checkpoint that uses the upstream symbol order.
try:
    from text.korean.symbols import CHOSUNG, JUNGSUNG, JONGSUNG
    for _ks in CHOSUNG + JUNGSUNG + JONGSUNG:
        if _ks not in symbols:
            symbols.append(_ks)
except ImportError:
    pass

# Special symbol ids
SPACE_ID = symbols.index(" ")
