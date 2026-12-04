#!/usr/bin/env python3
"""Extra general Telugu data for the cycle-2 mix (no training here).

Two sources, both already used in cycle 1 — this only takes MORE rows
from the same pools:

  1. Samanantar te (streamed from HF, same as prepare_data.py):
     cycle 1 took the FIRST 800 accepted rows per direction
     (en->te, te->en). This script skips those 800 and takes the NEXT
     400 per direction — genuinely new parallel sentences, not
     duplicates and not upsampling.
  2. FLORES-200 dev hi<->te remainder: cycle 1 used the 773 line-pairs
     passing the 3-30 word filter. The remaining 224 pairs are longer
     news sentences (31-65 words); the 206 passing a relaxed 3-40 word
     cap are taken here, both directions. train.py truncates at 128
     tokens, so 40-word sentences still fit.

Guards (same as prepare_data.py, plus):
  * clean(): 3-30 words (Samanantar) / 3-40 words (FLORES remainder),
    no URLs, non-empty.
  * dedup against training/data/train.jsonl (skip anything already in it).
  * overlap check against training/data/eval_flores.jsonl (devtest):
    no new src may equal any eval src — dev and devtest are disjoint
    splits, but the check is cheap and the assert is loud.

Run (needs the `datasets` package; the repo venv's copy is broken by a
huggingface_hub version skew, so use a throwaway venv):
  python3 -m venv /home/hatch/workspace/.venvs/sam-venv && /home/hatch/workspace/.venvs/sam-venv/bin/pip install datasets
  /home/hatch/workspace/.venvs/sam-venv/bin/python training/build_extra_general_te.py
Output: training/data/extra_general_te.jsonl
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
URL_RE = re.compile(r"https?://|www\.")
LANG = {"en": "eng_Latn", "hi": "hin_Deva", "te": "tel_Telu", "gu": "guj_Gujr"}
TAKE_PER_DIR = 400   # cycle 2's extra take per direction
MAX_SCANNED = 300000


def clean(src, tgt, max_words=30):
    src, tgt = (src or "").strip(), (tgt or "").strip()
    if not src or not tgt:
        return None
    if URL_RE.search(src) or URL_RE.search(tgt):
        return None
    ws, wt = len(src.split()), len(tgt.split())
    if not (3 <= ws <= max_words and 3 <= wt <= max_words):
        return None
    return src, tgt


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    from datasets import load_dataset

    train = load(os.path.join(DATA, "train.jsonl"))
    seen = {(r["src_lang"], r["tgt_lang"], r["src"], r["tgt"]) for r in train}
    eval_srcs = {r["src"] for r in load(os.path.join(DATA, "eval_flores.jsonl"))}
    extra = []

    def add(src_lang, tgt_lang, src, tgt, source, max_words=30):
        c = clean(src, tgt, max_words)
        if not c:
            return False
        src, tgt = c
        key = (LANG[src_lang], LANG[tgt_lang], src, tgt)
        if key in seen:
            return False
        if src in eval_srcs:
            raise AssertionError(f"eval overlap: {src!r}")
        seen.add(key)
        extra.append({"src_lang": LANG[src_lang], "tgt_lang": LANG[tgt_lang],
                      "src": src, "tgt": tgt, "source": source})
        return True

    # --- 1. Samanantar te: first 400 NEW rows per direction ---
    # Cycle 1 took the first 800 accepted rows per direction; `seen` is
    # seeded with train.jsonl, so any cycle-1 row is excluded by the
    # dedup inside add(). Streaming in dataset order, the first 400
    # rows that pass clean() and are NOT already in train.jsonl are
    # exactly the next 400. (No separate skip counter: the dedup IS the
    # skip, and it is order-independent.)
    print("[samanantar] te streaming ...", flush=True)
    ds = load_dataset("ai4bharat/samanantar", "te", split="train", streaming=True)
    got = {"fwd": 0, "rev": 0}
    skipped_known = 0
    scanned = 0
    for row in ds:
        scanned += 1
        if scanned > MAX_SCANNED:
            break
        # count (don't add) rows cycle 1 already took, for the log line
        for a, b, s, t in (("en", "te", row["src"], row["tgt"]),
                           ("te", "en", row["tgt"], row["src"])):
            c = clean(s, t)
            if c and (LANG[a], LANG[b], c[0], c[1]) in seen:
                skipped_known += 1
        if got["fwd"] < TAKE_PER_DIR:
            if add("en", "te", row["src"], row["tgt"], "samanantar-en-te"):
                got["fwd"] += 1
        if got["rev"] < TAKE_PER_DIR:
            if add("te", "en", row["tgt"], row["src"], "samanantar-te-en"):
                got["rev"] += 1
        if got["fwd"] >= TAKE_PER_DIR and got["rev"] >= TAKE_PER_DIR:
            break
    print(f"  scanned {scanned}; already-in-train rows seen {skipped_known}; "
          f"extra en->te {got['fwd']}, te->en {got['rev']}", flush=True)

    # --- 2. FLORES-200 dev hi<->te remainder (3-40 word cap) ---
    print("[flores] dev hi<->te remainder ...", flush=True)
    hi_dev = [l.rstrip("\n") for l in
              open(os.path.join(DATA, "flores200_dataset", "dev", "hin_Deva.dev"),
                   encoding="utf-8") if l.strip()]
    te_dev = [l.rstrip("\n") for l in
              open(os.path.join(DATA, "flores200_dataset", "dev", "tel_Telu.dev"),
                   encoding="utf-8") if l.strip()]
    n_fl = 0
    for i in range(min(len(hi_dev), len(te_dev))):
        if add("hi", "te", hi_dev[i], te_dev[i], "flores-dev", max_words=40):
            n_fl += 1
        if add("te", "hi", te_dev[i], hi_dev[i], "flores-dev", max_words=40):
            n_fl += 1
    print(f"  flores remainder added: {n_fl}", flush=True)

    out_path = os.path.join(DATA, "extra_general_te.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in extra:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import collections
    print(collections.Counter((r["src_lang"], r["tgt_lang"], r["source"])
                              for r in extra))
    print(f"wrote {len(extra)} rows -> {out_path}")


if __name__ == "__main__":
    main()
