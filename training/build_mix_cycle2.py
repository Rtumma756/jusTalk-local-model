#!/usr/bin/env python3
"""Build the cycle-2 training mix (definition only — no training here).

Cycle 1 verdict (results/cycle1-verdict.md): NOT kept — Flores chrF
55.78 -> 55.33. en->te regressed notably (57.31 -> 54.80 chrF), gu->en
"how are you" still renders "why are you". Cycle 2 changes the mix:

  * MORE general Telugu: train.jsonl (6,346) + extra_general_te.jsonl
    (1,152 new rows: 800 Samanantar en<->te past cycle 1's first 800,
    352 FLORES-dev hi<->te remainder at a 40-word cap). Telugu-involving
    general rows rise 3,146 -> 4,298.
  * LOWER targeted share: 19.99% -> ~10.5% (880 of 8,378).
  * NEW targeted set: 200 gu->en how/why contrast pairs
    (synthetic_how_gu_en.jsonl) + 240 greetings + 440 code-mixed.
    The 2,578 Groq-expanded greetings are NOT in this mix (medium run
    only).

  top-up mix:  7,498 general + 880 targeted = 8,378 rows,
               targeted share 10.50%
  config:      LoRA r=16, lr 2e-4, 1 epoch (same as cycle 1 — the mix
               is the variable under test, not the hyperparameters).

Run:  python3 training/build_mix_cycle2.py
Outputs:
  training/data/mix-cycle2-topup.jsonl  — shuffled (seed 23) training file
  training/mix-cycle2.json             — counts, shares, run definition
  training/synthetic-spotcheck-cycle2.md — 24 sampled pairs for the
               user's human spot-check BEFORE any training consumes them
"""
import collections
import json
import os
import random

random.seed(23)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MAX_TARGETED_SHARE = 0.12
GREETINGS_PER_DIR = 20
CODEMIX_N = 440
SPOTCHECK_N = 24


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    general = load(os.path.join(DATA, "train.jsonl")) + \
        load(os.path.join(DATA, "extra_general_te.jsonl"))
    how = load(os.path.join(DATA, "synthetic_how_gu_en.jsonl"))
    greetings_all = load(os.path.join(DATA, "synthetic_greetings.jsonl"))
    codemix_all = load(os.path.join(DATA, "synthetic_codemix.jsonl"))
    probe_srcs = {r["src"] for r in load(os.path.join(DATA, "probe.jsonl"))}
    eval_srcs = {r["src"] for r in load(os.path.join(DATA, "eval_flores.jsonl"))}

    # --- greetings subset: 20 per direction, morning anchor forced ---
    # The how bank re-teaches a few greeting sentences (e.g. "namaste,
    # tame kem cho?") — drop those from the greeting pool first so the
    # mix has no duplicate rows; backfill to 20/dir from the same dir.
    how_keys = {(r["src_lang"], r["tgt_lang"], r["src"], r["tgt"])
                for r in how}
    greetings_pool = [r for r in greetings_all
                      if (r["src_lang"], r["tgt_lang"], r["src"], r["tgt"])
                      not in how_keys]
    print(f"greetings pool after how-overlap dedup: {len(greetings_pool)} "
          f"(was {len(greetings_all)})")
    by_dir = collections.defaultdict(list)
    for r in greetings_pool:
        by_dir[(r["src_lang"], r["tgt_lang"])].append(r)
    anchors = {
        ("eng_Latn", "hin_Deva"): "Good morning.",
        ("eng_Latn", "tel_Telu"): "Good morning.",
        ("eng_Latn", "guj_Gujr"): "Good morning.",
        ("hin_Deva", "eng_Latn"): "नमस्ते, आप कैसे हैं?",
        ("tel_Telu", "eng_Latn"): "నమస్కారం, మీరు ఎలా ఉన్నారు?",
        ("guj_Gujr", "eng_Latn"): "નમસ્તે, તમે કેમ છો?",
    }
    greetings = []
    for d, rows in sorted(by_dir.items()):
        anchor = [r for r in rows if r["src"] == anchors.get(d)] if d in anchors else []
        rest = [r for r in rows if r not in anchor]
        random.shuffle(rest)
        take = anchor + rest[:GREETINGS_PER_DIR - len(anchor)]
        assert len(take) == GREETINGS_PER_DIR, f"{d}: only {len(take)}"
        greetings.extend(take)

    # --- codemix subset: first 440 of a fresh shuffle ---
    # (defensive dedup vs the how/greeting picks — no overlap expected,
    # code-mixed sources carry Latin-script mixing by construction)
    picked_keys = how_keys | {(r["src_lang"], r["tgt_lang"], r["src"], r["tgt"])
                              for r in greetings}
    codemix_pool = [r for r in codemix_all
                    if (r["src_lang"], r["tgt_lang"], r["src"], r["tgt"])
                    not in picked_keys]
    codemix_shuffled = codemix_pool[:]
    random.shuffle(codemix_shuffled)
    codemix = codemix_shuffled[:CODEMIX_N]

    targeted = how + greetings + codemix
    mix = general + targeted
    random.shuffle(mix)
    share = len(targeted) / len(mix)
    assert share <= MAX_TARGETED_SHARE, f"targeted share {share:.3f} > 12%"

    # --- guards: no probe/eval contamination, no duplicates ---
    mix_keys = [(r["src_lang"], r["tgt_lang"], r["src"], r["tgt"]) for r in mix]
    assert len(set(mix_keys)) == len(mix_keys), "duplicate rows in mix"
    assert not ({r["src"] for r in mix} & probe_srcs), "probe src in mix"
    assert not ({r["src"] for r in mix} & eval_srcs), "eval src in mix"

    out_path = os.path.join(DATA, "mix-cycle2-topup.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in mix:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    gen_by_dir = collections.Counter(
        (r["src_lang"], r["tgt_lang"]) for r in general)
    gen_te = sum(v for (a, b), v in gen_by_dir.items()
                 if "tel_Telu" in (a, b))
    definition = {
        "cycle": 2,
        "rule": "targeted pairs <= 12% of the mix (down from 20% in cycle 1)",
        "why": "cycle 1 did not keep (chrF 55.78->55.33): en->te regressed "
               "and gu->en how->why persisted. Cycle 2 adds general Telugu, "
               "cuts targeted share ~in half, and targets gu->en how/why.",
        "general": {
            "train.jsonl": {"rows": 6346,
                            "note": "5,800 Samanantar + 546 FLORES hi<->te"},
            "extra_general_te.jsonl": {
                "rows": 1152,
                "by_source": {
                    "samanantar-en-te": 400, "samanantar-te-en": 400,
                    "flores-dev": 352},
                "note": "Samanantar: next 400/dir past cycle 1's first 800 "
                        "(dedup vs train.jsonl). FLORES dev hi<->te "
                        "remainder at a 40-word cap (cycle 1 used the "
                        "3-30-word lines)."},
            "total_rows": len(general),
            "telugu_involving_rows": gen_te,
            "per_direction": {f"{a}->{b}": v
                              for (a, b), v in sorted(gen_by_dir.items())},
        },
        "targeted": {
            "how_gu_en": {"file": "training/data/synthetic_how_gu_en.jsonl",
                          "rows": len(how),
                          "note": "160 gu->en 'how' + 40 'why' contrast "
                                  "pairs (kem/kevi-rite/kevo vs sha-mate)"},
            "greetings": {"file": "training/data/synthetic_greetings.jsonl",
                          "rows": len(greetings),
                          "note": "20 per direction, morning anchor forced"},
            "codemix": {"file": "training/data/synthetic_codemix.jsonl",
                        "rows": len(codemix),
                        "by_source": {
                            k: sum(1 for r in codemix if r["source"] == k)
                            for k in sorted({r["source"] for r in codemix})}},
            "total": len(targeted),
        },
        "mixes": {
            "topup": {
                "file": "training/data/mix-cycle2-topup.jsonl",
                "general_rows": len(general),
                "targeted_rows": len(targeted),
                "targeted_how_gu_en": len(how),
                "targeted_greetings": len(greetings),
                "targeted_codemix": len(codemix),
                "total_rows": len(mix),
                "targeted_share": round(share, 4),
                "status": "built, awaiting user spot-check approval",
                "config": "LoRA r=16, lr 2e-4, 1 epoch (same as cycle 1 — "
                          "the mix is the variable under test)",
            },
        },
        "not_in_this_mix": {
            "synthetic_greetings_expanded.jsonl": "2,578 Groq-paraphrased "
                "greeting pairs — cleared for the FUTURE medium run only, "
                "not this top-up.",
            "held_back_codemix": len(codemix_all) - CODEMIX_N,
        },
    }
    def_path = os.path.join(HERE, "mix-cycle2.json")
    with open(def_path, "w", encoding="utf-8") as f:
        json.dump(definition, f, indent=2, ensure_ascii=False)

    print(f"top-up mix: {len(mix)} rows ({len(general)} general + "
          f"{len(targeted)} targeted, targeted share {share:.2%}) "
          f"-> {out_path}")
    print(f"general Telugu-involving rows: {gen_te} "
          f"(cycle 1: 3,146)")
    print(f"mix definition -> {def_path}")

    # --- spot-check: 24 sampled pairs across the new/changed parts ---
    extra = load(os.path.join(DATA, "extra_general_te.jsonl"))
    sam = [r for r in extra if r["source"].startswith("samanantar")]
    flo = [r for r in extra if r["source"] == "flores-dev"]
    sample = ([("how-gu-en", r) for r in random.sample(how, 8)] +
              [("extra-te (samanantar)", r) for r in random.sample(sam, 3)] +
              [("extra-te (flores-dev)", r) for r in random.sample(flo, 3)] +
              [("codemix", r) for r in random.sample(codemix, 5)] +
              [("greetings", r) for r in random.sample(greetings, 5)])
    random.shuffle(sample)
    lines = ["# Synthetic data spot-check — cycle 2",
             "",
             "20–30 sampled pairs for the user's human check **before any",
             "training consumes them**. Mark any wrong pair — a bad synthetic",
             "pair teaches a bad translation. Nothing here has been trained on.",
             "",
             "Cycle-2 changes vs cycle 1: targeted share cut 19.99% → "
             f"{share:.2%}; general Telugu raised (extra 1,152 rows); new "
             "gu→en how/why contrast bank (160 how + 40 why) targeting the "
             "cycle-1 probe failure.",
             "",
             "| # | Set | Direction | Source | Target |",
             "|---|-----|-----------|--------|--------|"]
    for i, (s, r) in enumerate(sample, 1):
        lines.append(f"| {i} | {s} | {r['src_lang']} → {r['tgt_lang']} | "
                     f"{r['src']} | {r['tgt']} |")
    lines += ["",
              f"Sampled from {len(how)} how/why pairs, {len(extra)} extra "
              f"Telugu general rows, {len(codemix)} code-mixed pairs in the "
              f"mix and {len(greetings)} greeting pairs in the mix (seed 23).",
              "Full files: `training/data/synthetic_how_gu_en.jsonl`, "
              "`training/data/extra_general_te.jsonl`, "
              "`training/data/synthetic_codemix.jsonl`, "
              "`training/data/synthetic_greetings.jsonl`.",
              f"Mix: `training/data/mix-cycle2-topup.jsonl` "
              f"({len(mix)} rows, targeted share {share:.2%})."]
    sc_path = os.path.join(HERE, "synthetic-spotcheck-cycle2.md")
    with open(sc_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"spot-check ({len(sample)} pairs) -> {sc_path}")


if __name__ == "__main__":
    main()
