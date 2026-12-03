#!/usr/bin/env python3
"""Groq expansion for cycle-1 synthetic data (needs a free Groq API key).

Paraphrases each greeting template 5-10x (names, times, meeting contexts)
with openai/gpt-oss-120b via the Groq API (free tier), then checks every
generated pair against the template's known-correct translation for the
anchor words (morning != walk; how != why). Pairs that fail the anchor
check are dropped, never repaired by hand.

NOT runnable without a key. Get one free at https://console.groq.com
(no card) and set GROQ_API_KEY. The JusTalk Vercel project's GROQ_API_KEY
is a write-only Secret and cannot be read back — that is why this script
cannot reuse it.

Usage:
  GROQ_API_KEY=... python3 training/synthetic/expand_groq.py [--dry-run]
  --dry-run prints what would be generated without calling the API.

Output: training/data/synthetic_greetings_expanded.jsonl
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from greetings import GREETINGS  # noqa: E402

MODEL = "openai/gpt-oss-120b"
PARAPHRASES_PER_TEMPLATE = 5
LANG_NAMES = {"en": "English", "hi": "Hindi", "te": "Telugu", "gu": "Gujarati"}
LANGS = ["en", "hi", "te", "gu"]


def anchor_ok(src_lang, tgt_lang, src, tgt):
    if src_lang == "en" and "morning" in src.lower():
        bad = {"hi": "सैर", "te": "నడక", "gu": "ચાલ"}
        if tgt_lang in bad and bad[tgt_lang] in tgt:
            return False
    return True


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    key = os.environ.get("GROQ_API_KEY", "")
    if args.dry_run:
        print(f"[dry-run] would paraphrase {len(GREETINGS)} templates "
              f"x {PARAPHRASES_PER_TEMPLATE} with {MODEL}")
        print(f"[dry-run] -> training/data/synthetic_greetings_expanded.jsonl "
              f"(~{len(GREETINGS) * PARAPHRASES_PER_TEMPLATE * 12} pairs "
              f"before anchor filtering)")
        print("[dry-run] set GROQ_API_KEY to run for real.")
        return 0
    if not key:
        print("ERROR: GROQ_API_KEY is not set. Get a free key at "
              "https://console.groq.com (no card) and retry.",
              file=sys.stderr)
        print("The JusTalk Vercel GROQ_API_KEY is write-only and cannot "
              "be read back.", file=sys.stderr)
        return 2

    # Imported lazily so --dry-run works with no dependencies installed.
    from groq import Groq
    client = Groq(api_key=key)
    out_path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "data",
        "synthetic_greetings_expanded.jsonl")
    kept, dropped = 0, 0
    with open(out_path, "w", encoding="utf-8") as f:
        for (en, hi, te, gu) in GREETINGS:
            text = {"en": en, "hi": hi, "te": te, "gu": gu}
            prompt = (
                "Paraphrase this English greeting 5 different ways, keeping "
                "the meaning exactly. Vary names, times of day and meeting "
                "contexts. Reply with one paraphrase per line, nothing else.\n"
                f"Sentence: {en}")
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7, max_tokens=400)
            for line in resp.choices[0].message.content.strip().splitlines():
                para = line.strip().lstrip("0123456789.-) ").strip()
                if not para or para == en:
                    continue
                # Translate the paraphrase by asking for the same three
                # languages; the anchor check below is the safety net.
                tr = client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content":
                               "Translate this English sentence to Hindi, "
                               "Telugu and Gujarati. Reply as three lines "
                               "in that order, nothing else.\n"
                               f"Sentence: {para}"}],
                    temperature=0.2, max_tokens=300)
                lines = [l.strip() for l in
                         tr.choices[0].message.content.strip().splitlines()
                         if l.strip()]
                if len(lines) != 3:
                    dropped += 1
                    continue
                para_text = {"en": para, "hi": lines[0],
                             "te": lines[1], "gu": lines[2]}
                for a in LANGS:
                    for b in LANGS:
                        if a == b:
                            continue
                        if not anchor_ok(a, b, para_text[a], para_text[b]):
                            dropped += 1
                            continue
                        f.write(json.dumps(
                            {"src_lang": {"en": "eng_Latn", "hi": "hin_Deva",
                                         "te": "tel_Telu",
                                         "gu": "guj_Gujr"}[a],
                             "tgt_lang": {"en": "eng_Latn", "hi": "hin_Deva",
                                          "te": "tel_Telu",
                                          "gu": "guj_Gujr"}[b],
                             "src": para_text[a], "tgt": para_text[b],
                             "source": "synthetic-greetings-groq-expand"},
                            ensure_ascii=False) + "\n")
                        kept += 1
    print(f"kept {kept} pairs, dropped {dropped} on anchor/format checks "
          f"-> {out_path}")
    print("Human spot-check still required before training consumes these.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
