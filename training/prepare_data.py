#!/usr/bin/env python3
"""Prepare fine-tune + eval data for JusTalk's local NLLB model.

Sources (all public, see TRAINING.md for licences):
  - Samanantar (ai4bharat/samanantar, CC-BY-NC-4.0 on HF) — streamed,
    sampled, filtered. en<->hi/te/gu.
  - FLORES-200 dev (facebook/flores, CC-BY-SA) — hi<->te pairs via the
    shared sentence ids (Samanantar's HF release is English-centric only).
  - FLORES-200 devtest — held-out eval, 100 pairs per direction.
  - probe.jsonl — the 18 sample sentences from bench-translate.mjs,
    for before/after comparison (NEVER trained on).

Outputs (training/data/):
  train.jsonl       {src_lang, tgt_lang, src, tgt, source}
  eval_flores.jsonl {src_lang, tgt_lang, src, tgt}
  probe.jsonl       {src_lang, tgt_lang, src, tgt}
"""
import json
import os
import random
import re
import sys

random.seed(13)
OUT = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(OUT, exist_ok=True)

LANG = {"en": "eng_Latn", "hi": "hin_Deva", "te": "tel_Telu", "gu": "guj_Gujr"}
URL_RE = re.compile(r"https?://|www\.")


def clean(src: str, tgt: str):
    src, tgt = (src or "").strip(), (tgt or "").strip()
    if not src or not tgt:
        return None
    if URL_RE.search(src) or URL_RE.search(tgt):
        return None
    ws, wt = len(src.split()), len(tgt.split())
    if not (3 <= ws <= 30 and 3 <= wt <= 30):
        return None
    # drop near-duplicates of the same English side handled by caller
    return src, tgt


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {path}")


# FLORES-200 is gated on the HF Hub (needs a token) and no longer in the
# GitHub repo. The official tarball is public at
# https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz (25 MB).
# Download once, extract, and point FLORES_DIR at it. Files are one sentence
# per line, aligned across languages by line number.
FLORES_DIR = os.path.join(OUT, "flores200_dataset")


def flores_lines(lang_code: str, split: str):
    path = os.path.join(FLORES_DIR, split, f"{lang_code}.{split}")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"missing {path} — download https://dl.fbaipublicfiles.com/nllb/"
            "flores200_dataset.tar.gz and extract it under training/data/")
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f if l.strip()]


def main():
    from datasets import load_dataset

    per_dir = int(os.environ.get("PER_DIR", "800"))
    train, seen = [], set()

    def add(src_lang, tgt_lang, src, tgt, source):
        c = clean(src, tgt)
        if not c:
            return False
        src, tgt = c
        key = (src_lang, tgt_lang, src, tgt)
        if key in seen:
            return False
        seen.add(key)
        train.append({"src_lang": LANG[src_lang], "tgt_lang": LANG[tgt_lang],
                      "src": src, "tgt": tgt, "source": source})
        return True

    # --- Samanantar: en<->hi/te/gu (streamed, sampled) ---
    for lang in ("hi", "te", "gu"):
        print(f"[samanantar] {lang} ...", flush=True)
        ds = load_dataset("ai4bharat/samanantar", lang, split="train", streaming=True)
        got = {"fwd": 0, "rev": 0}
        scanned = 0
        for row in ds:
            scanned += 1
            if scanned > 60000:
                break
            if got["fwd"] < per_dir and add("en", lang, row["src"], row["tgt"], f"samanantar-en-{lang}"):
                got["fwd"] += 1
            if got["rev"] < per_dir and add(lang, "en", row["tgt"], row["src"], f"samanantar-{lang}-en"):
                got["rev"] += 1
            if got["fwd"] >= per_dir and got["rev"] >= per_dir:
                break
        print(f"  en->{lang}: {got['fwd']}, {lang}->en: {got['rev']} (scanned {scanned})", flush=True)

    # --- FLORES-200 dev: hi<->te via shared line numbers ---
    print("[flores] dev hi<->te ...", flush=True)
    hi_dev = flores_lines("hin_Deva", "dev")
    te_dev = flores_lines("tel_Telu", "dev")
    idxs = list(range(min(len(hi_dev), len(te_dev))))
    random.shuffle(idxs)
    n_hi_te = 0
    for i in idxs:
        if add("hi", "te", hi_dev[i], te_dev[i], "flores-dev"):
            n_hi_te += 1
        add("te", "hi", te_dev[i], hi_dev[i], "flores-dev")
    print(f"  hi->te: {n_hi_te} (te->hi same lines)", flush=True)

    write_jsonl(os.path.join(OUT, "train.jsonl"), train)

    # --- FLORES-200 devtest: held-out eval, 100 per direction ---
    print("[flores] devtest eval ...", flush=True)
    eval_rows = []
    cache = {lang: flores_lines(LANG[lang], "devtest")
             for lang in ("en", "hi", "te", "gu")}
    n = min(len(v) for v in cache.values())
    for (a, b) in [("en", "hi"), ("en", "te"), ("en", "gu"),
                   ("hi", "en"), ("te", "en"), ("gu", "en"),
                   ("hi", "te"), ("te", "hi")]:
        idxs = list(range(n))
        random.shuffle(idxs)
        for i in idxs[:100]:
            eval_rows.append({"src_lang": LANG[a], "tgt_lang": LANG[b],
                              "src": cache[a][i], "tgt": cache[b][i]})
    write_jsonl(os.path.join(OUT, "eval_flores.jsonl"), eval_rows)

    # --- Probe: the 18 bench sentences (eval only, never trained on) ---
    from probe_sentences import PROBE
    write_jsonl(os.path.join(OUT, "probe.jsonl"), PROBE)
    print("done")


if __name__ == "__main__":
    sys.exit(main())
