#!/usr/bin/env python3
"""Build cycle-1 synthetic data for the JusTalk local model (no LLM needed).

Reads the hand-written template banks in training/synthetic/ and produces:
  training/data/synthetic_greetings.jsonl  — 12 directions x 60 templates
  training/data/synthetic_codemix.jsonl    — templates + slot variants +
                                              deterministic injection
  training/synthetic-spotcheck-cycle1.md   — 24 sampled pairs for the
                                              user's spot-check (gate before
                                              any training consumes them)

Rules enforced here, not by hand:
  - anchor checks: "morning" never becomes a walk; "how are you" never
    becomes "why" (the two flagship probe errors).
  - injection is token-exact only (whole tokens, never substrings), so
    "कॉलेज" can never become "callेज".
  - injected pairs never collide with probe.jsonl (eval-only, never trained).
  - dedupe on (src_lang, tgt_lang, src, tgt); every row carries a "source"
    tag so its provenance is auditable.
  - no Groq / LLM calls anywhere in this script. Groq expansion is a
    separate step (training/synthetic/expand_groq.py) that needs a free
    Groq API key — see SYNTHETIC-DATA.md.

Run:  python3 training/synthetic/build_synthetic.py
"""
import json
import os
import random
import re
import sys

random.seed(13)
HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
DATA = os.path.join(TRAINING, "data")
sys.path.insert(0, HERE)

from greetings import GREETINGS  # noqa: E402
from codemix import (  # noqa: E402
    MIXED_INDIC, MIXED_ROMAN, MIXED_EN, SLOT_TEMPLATES, SLOTS,
    ROMAN_SLOTS, LOAN_HI, LOAN_TE, LOAN_GU, DISCOURSE_EN,
    DISCOURSE_EN_CAP,
)

LANG = {"en": "eng_Latn", "hi": "hin_Deva", "te": "tel_Telu", "gu": "guj_Gujr"}
LANGS = ["en", "hi", "te", "gu"]
PUNCT = "।.,?!;:\"'()[]"


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {path}")


# --- anchor checks ---------------------------------------------------------
def greeting_anchor_ok(src_lang, tgt_lang, src, tgt):
    """The two flagship errors must not appear in hand-written ground truth."""
    if src_lang == "eng_Latn" and "morning" in src.lower():
        if tgt_lang == "hin_Deva":
            if "सैर" in tgt or not ("प्रभात" in tgt or "सुबह" in tgt):
                return False
        if tgt_lang == "tel_Telu":
            if "నడక" in tgt or not ("శుభోదయం" in tgt or "ఉదయం" in tgt):
                return False
        if tgt_lang == "guj_Gujr":
            if "ચાલ" in tgt or not ("સુપ્રભાત" in tgt or "સવાર" in tgt):
                return False
    # "how are you" must stay a question about *you* — "How is your
    # mother?" also contains ఎలా ఉన్నారు / कैसे हैं, but is correctly not
    # "how are you", so match the full "you" phrase, not the bare verb.
    how_markers = {"hin_Deva": "आप कैसे हैं", "tel_Telu": "మీరు ఎలా ఉన్నారు",
                   "guj_Gujr": "તમે કેમ છો"}
    if src_lang in how_markers and how_markers[src_lang] in src \
            and tgt_lang == "eng_Latn":
        if "how are you" not in tgt.lower() or "why" in tgt.lower():
            return False
    return True


def build_greetings():
    rows = []
    for (en, hi, te, gu) in GREETINGS:
        text = {"en": en, "hi": hi, "te": te, "gu": gu}
        for a in LANGS:
            for b in LANGS:
                if a == b:
                    continue
                src, tgt = text[a], text[b]
                if not greeting_anchor_ok(LANG[a], LANG[b], src, tgt):
                    raise SystemExit(
                        f"ANCHOR FAIL {a}->{b}: {src!r} => {tgt!r}")
                rows.append({"src_lang": LANG[a], "tgt_lang": LANG[b],
                             "src": src, "tgt": tgt,
                             "source": "synthetic-greetings-template"})
    return rows


# --- code-mixed templates ---------------------------------------------------
def build_codemix_templates():
    rows = []
    for (hi, te, gu, en) in MIXED_INDIC:
        for src_lang, src in (("hi", hi), ("te", te), ("gu", gu)):
            rows.append({"src_lang": LANG[src_lang], "tgt_lang": LANG["en"],
                         "src": src, "tgt": en,
                         "source": "synthetic-codemix-template"})
    for (roman, hi, te, gu) in MIXED_ROMAN:
        # romanized mixed input follows the probe convention: src_lang eng_Latn
        for tgt_lang, tgt in (("hi", hi), ("te", te), ("gu", gu)):
            rows.append({"src_lang": LANG["en"], "tgt_lang": LANG[tgt_lang],
                         "src": roman, "tgt": tgt,
                         "source": "synthetic-codemix-template"})
    for (en_mixed, hi, te, gu) in MIXED_EN:
        for tgt_lang, tgt in (("hi", hi), ("te", te), ("gu", gu)):
            rows.append({"src_lang": LANG["en"], "tgt_lang": LANG[tgt_lang],
                         "src": en_mixed, "tgt": tgt,
                         "source": "synthetic-codemix-template"})
    return rows


def expand_slot_templates():
    rows = []
    for t in SLOT_TEMPLATES:
        pattern, slot = t["pattern"], t["slot"]
        values = (ROMAN_SLOTS if pattern == "roman" else SLOTS)[slot]
        for v in values:
            if isinstance(v, str):  # name slots: same string all languages
                vals = {"en": v, "hi": v, "te": v, "gu": v, "roman": v}
            else:
                vals = {"en": v[0], "hi": v[1], "te": v[2], "gu": v[3],
                        "roman": v[0]}
            # substitute per language key explicitly
            def fill(key):
                s = t[key]
                lang = "roman" if key == "roman" else key
                return s.replace("{slot}", vals[lang])
            if pattern == "indic":
                for src_lang in ("hi", "te", "gu"):
                    rows.append({"src_lang": LANG[src_lang],
                                 "tgt_lang": LANG["en"],
                                 "src": fill(src_lang), "tgt": fill("en"),
                                 "source": "synthetic-codemix-slot"})
            elif pattern == "roman":
                for tgt_lang in ("hi", "te", "gu"):
                    rows.append({"src_lang": LANG["en"],
                                 "tgt_lang": LANG[tgt_lang],
                                 "src": fill("roman"), "tgt": fill(tgt_lang),
                                 "source": "synthetic-codemix-slot"})
            elif pattern == "en":
                for tgt_lang in ("hi", "te", "gu"):
                    rows.append({"src_lang": LANG["en"],
                                 "tgt_lang": LANG[tgt_lang],
                                 "src": fill("en"), "tgt": fill(tgt_lang),
                                 "source": "synthetic-codemix-slot"})
    return rows


# --- deterministic injection -----------------------------------------------
def split_token(tok):
    """Split one whitespace token into (leading punct, core, trailing punct)."""
    lead, core, trail = "", tok, ""
    while core and core[0] in PUNCT:
        lead += core[0]
        core = core[1:]
    while core and core[-1] in PUNCT:
        trail = core[-1] + trail
        core = core[:-1]
    return lead, core, trail


def inject_loanwords(sentence, loan_map):
    """Replace whole Indic loanword tokens with Latin English. Returns
    (mixed, n_replaced). Never touches substrings of longer words."""
    out, n = [], 0
    for tok in sentence.split(" "):
        lead, core, trail = split_token(tok)
        if core in loan_map:
            out.append(lead + loan_map[core] + trail)
            n += 1
        else:
            out.append(tok)
    return " ".join(out), n


def inject_discourse(sentence):
    """Replace whole English time/place words with Latin-script Indic
    discourse words. Returns (mixed, n_replaced)."""
    out, n = [], 0
    for tok in sentence.split(" "):
        lead, core, trail = split_token(tok)
        if core in DISCOURSE_EN:
            out.append(lead + DISCOURSE_EN[core] + trail)
            n += 1
        elif core in DISCOURSE_EN_CAP:
            out.append(lead + DISCOURSE_EN_CAP[core] + trail)
            n += 1
        else:
            out.append(tok)
    return " ".join(out), n


def build_injection():
    train_path = os.path.join(DATA, "train.jsonl")
    probe_srcs = set()
    probe_path = os.path.join(DATA, "probe.jsonl")
    if os.path.exists(probe_path):
        for line in open(probe_path, encoding="utf-8"):
            probe_srcs.add(json.loads(line)["src"])
    rows = []
    loan_maps = {"hin_Deva": LOAN_HI, "tel_Telu": LOAN_TE, "guj_Gujr": LOAN_GU}
    for line in open(train_path, encoding="utf-8"):
        r = json.loads(line)
        # (a) Indic-matrix: Indic source -> en target, swap loanwords to Latin
        if r["src_lang"] in loan_maps and r["tgt_lang"] == "eng_Latn":
            mixed, n = inject_loanwords(r["src"], loan_maps[r["src_lang"]])
            if n and mixed != r["src"] and mixed not in probe_srcs:
                rows.append({"src_lang": r["src_lang"],
                             "tgt_lang": "eng_Latn", "src": mixed,
                             "tgt": r["tgt"],
                             "source": "synthetic-codemix-inject-indic"})
        # (b) English-matrix: English source -> Indic target, swap in
        #     Latin-script discourse words; target unchanged.
        if r["src_lang"] == "eng_Latn" and r["tgt_lang"] != "eng_Latn":
            mixed, n = inject_discourse(r["src"])
            if n and mixed != r["src"] and mixed not in probe_srcs:
                rows.append({"src_lang": "eng_Latn",
                             "tgt_lang": r["tgt_lang"], "src": mixed,
                             "tgt": r["tgt"],
                             "source": "synthetic-codemix-inject-en"})
    return rows


SCRIPT_RANGES = {
    "hin_Deva": ("ऀ", "ॿ"),   # U+0900–U+097F Devanagari
    "tel_Telu": ("ఀ", "౿"),   # U+0C00–U+0C7F Telugu
    "guj_Gujr": ("઀", "૿"),   # U+0A80–U+0AFF Gujarati
}


def script_check(rows, label):
    """Any row claiming an Indic language must actually contain that script.
    This catches romanized text filed under a native-script language — the
    exact bug the slot templates had before this check existed."""
    for r in rows:
        for side in ("src_lang", "tgt_lang"):
            lang = r[side]
            if lang in SCRIPT_RANGES:
                lo, hi = SCRIPT_RANGES[lang]
                text = r["src" if side == "src_lang" else "tgt"]
                if not any(lo <= ch <= hi for ch in text):
                    raise SystemExit(
                        f"SCRIPT FAIL {label} {r['src_lang']}->{r['tgt_lang']}: "
                        f"{text!r} has no {lang} characters")


def dedupe(rows):
    seen, out = set(), []
    for r in rows:
        key = (r["src_lang"], r["tgt_lang"], r["src"], r["tgt"])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def count_by(rows, keyfn):
    from collections import Counter
    return dict(sorted(Counter(keyfn(r) for r in rows).items()))


def main():
    greetings = dedupe(build_greetings())
    codemix = dedupe(build_codemix_templates()
                     + expand_slot_templates()
                     + build_injection())
    script_check(greetings, "greetings")
    script_check(codemix, "codemix")
    write_jsonl(os.path.join(DATA, "synthetic_greetings.jsonl"), greetings)
    write_jsonl(os.path.join(DATA, "synthetic_codemix.jsonl"), codemix)

    print("\ngreetings by direction:",
          count_by(greetings, lambda r: f"{r['src_lang']}->{r['tgt_lang']}"))
    print("codemix by source:",
          count_by(codemix, lambda r: r["source"]))
    print("codemix by direction:",
          count_by(codemix, lambda r: f"{r['src_lang']}->{r['tgt_lang']}"))

    # --- spot-check sample: 24 pairs, stratified across both sets ---
    sample = []
    g = greetings[:]
    c = codemix[:]
    random.shuffle(g)
    random.shuffle(c)
    sample += [{"set": "greetings", **r} for r in g[:10]]
    sample += [{"set": "codemix", **r} for r in c[:14]]
    random.shuffle(sample)
    lines = ["# Synthetic data spot-check — cycle 1",
             "",
             "20–30 sampled pairs for the user's human check **before any",
             "training consumes them**. Mark any wrong pair — a bad synthetic",
             "pair teaches a bad translation. Nothing here has been trained on.",
             "",
             "| # | Set | Direction | Source | Target |",
             "|---|-----|-----------|--------|--------|"]
    for i, r in enumerate(sample, 1):
        direction = f"{r['src_lang']} → {r['tgt_lang']}"
        src = r["src"].replace("|", "\\|")
        tgt = r["tgt"].replace("|", "\\|")
        lines.append(f"| {i} | {r['set']} | {direction} | {src} | {tgt} |")
    lines += ["",
              f"Sampled from {len(greetings)} greeting pairs and "
              f"{len(codemix)} code-mixed pairs (seed 13).",
              "Full files: `training/data/synthetic_greetings.jsonl`, "
              "`training/data/synthetic_codemix.jsonl`."]
    path = os.path.join(TRAINING, "synthetic-spotcheck-cycle1.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(sample)} spot-check pairs -> {path}")


if __name__ == "__main__":
    main()
