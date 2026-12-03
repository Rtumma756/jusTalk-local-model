# The 18 sample sentences from bench-translate.mjs — the before/after probe set.
# Eval ONLY. Never trained on.
LANG = {"en": "eng_Latn", "hi": "hin_Deva", "te": "tel_Telu", "gu": "guj_Gujr"}

SENTENCES = {
    "en": [
        "Good morning, how are you? The meeting starts at ten o'clock.",
        "Please send me the report by tomorrow evening, and let me know if anything is missing.",
    ],
    "hi": [
        "नमस्ते, आप कैसे हैं? बैठक दस बजे शुरू होगी।",
        "कृपया मुझे कल शाम तक रिपोर्ट भेज दीजिए।",
    ],
    "te": [
        "నమస్కారం, మీరు ఎలా ఉన్నారు? సమావేశం పది గంటలకు ప్రారంభమవుతుంది.",
        "దయచేసి నాకు రేపు సాయంత్రం లోపు నివేదిక పంపండి.",
    ],
    "gu": [
        "નમસ્તે, તમે કેમ છો? મીટિંગ દસ વાગ્યે શરૂ થશે.",
        "કૃપા કરીને મને આવતીકાલે સાંજ સુધીમાં રિપોર્ટ મોકલો.",
    ],
}
PAIRS = [("en", "te"), ("en", "hi"), ("en", "gu"),
         ("te", "en"), ("hi", "en"), ("gu", "en"),
         ("hi", "te"), ("te", "hi")]
CODE_MIXED = [
    ("en", "hi", "Meeting kal hai, please join on time."),
    ("en", "te", "Meeting kal hai, please join on time."),
]

PROBE = []
for a, b in PAIRS:
    for s in SENTENCES[a]:
        PROBE.append({"src_lang": LANG[a], "tgt_lang": LANG[b], "src": s, "tgt": ""})
for a, b, s in CODE_MIXED:
    PROBE.append({"src_lang": LANG[a], "tgt_lang": LANG[b], "src": s, "tgt": ""})
