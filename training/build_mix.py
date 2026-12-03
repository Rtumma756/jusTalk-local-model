#!/usr/bin/env python3
"""Build the cycle-1 training mix (definition only — no training here).

Mix rule (SYNTHETIC-DATA.md): targeted pairs must stay <= ~20% of the mix,
or the model overfits greetings and forgets general translation.

  top-up mix:  all 720 greeting pairs + first 860 code-mixed pairs
               = 1,580 targeted + 6,346 general (train.jsonl)
               = 7,926 total, targeted share 19.93%
  medium mix (definition only): full targeted set (1,790) + 50,000 general
               Samanantar pairs (not yet built — needs prepare_data.py with
               PER_DIR raised; targeted share would be 3.5%).

Run:  python3 training/build_mix.py
Outputs:
  training/data/mix-cycle1-topup.jsonl  — shuffled (seed 13) training file
  training/mix-cycle1.json             — counts, shares, run definitions
"""
import json
import os
import random

random.seed(13)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MAX_TARGETED_SHARE = 0.20


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    general = load(os.path.join(DATA, "train.jsonl"))
    greetings = load(os.path.join(DATA, "synthetic_greetings.jsonl"))
    codemix = load(os.path.join(DATA, "synthetic_codemix.jsonl"))

    targeted_all = greetings + codemix
    # top-up: all greetings + codemix capped so targeted share stays <= 20%
    max_targeted = int(MAX_TARGETED_SHARE * len(general)
                       / (1 - MAX_TARGETED_SHARE))
    codemix_topup_n = max_targeted - len(greetings)
    codemix_shuffled = codemix[:]
    random.shuffle(codemix_shuffled)
    targeted_topup = greetings + codemix_shuffled[:codemix_topup_n]
    mix = general + targeted_topup
    random.shuffle(mix)
    share = len(targeted_topup) / len(mix)
    assert share <= MAX_TARGETED_SHARE, f"targeted share {share:.3f} > 20%"

    out_path = os.path.join(DATA, "mix-cycle1-topup.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in mix:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    definition = {
        "cycle": 1,
        "rule": "targeted pairs <= 20% of any training mix",
        "general": {"file": "training/data/train.jsonl",
                    "rows": len(general),
                    "note": "5,800 Samanantar + 546 FLORES hi<->te"},
        "targeted": {
            "greetings": {"file": "training/data/synthetic_greetings.jsonl",
                          "rows": len(greetings)},
            "codemix": {"file": "training/data/synthetic_codemix.jsonl",
                        "rows": len(codemix),
                        "by_source": {
                            k: sum(1 for r in codemix if r["source"] == k)
                            for k in sorted({r["source"] for r in codemix})}},
            "total": len(targeted_all),
        },
        "mixes": {
            "topup": {
                "file": "training/data/mix-cycle1-topup.jsonl",
                "general_rows": len(general),
                "targeted_rows": len(targeted_topup),
                "targeted_greetings": len(greetings),
                "targeted_codemix": codemix_topup_n,
                "total_rows": len(mix),
                "targeted_share": round(share, 4),
                "held_back_codemix_for_medium_run":
                    len(codemix) - codemix_topup_n,
                "status": "built, awaiting user spot-check approval",
                "config": "LoRA r=16, lr 2e-4, 1 epoch (per SYNTHETIC-DATA.md)",
            },
            "medium": {
                "general_rows": 50000,
                "targeted_rows": len(targeted_all),
                "targeted_share": round(len(targeted_all)
                                        / (50000 + len(targeted_all)), 4),
                "status": "definition only — 50k general set not yet built "
                          "(prepare_data.py PER_DIR raise needed)",
                "config": "LoRA r=16, lr 2e-4, 1 epoch",
            },
        },
        "groq_expansion": {
            "status": "BLOCKED — no Groq API key reachable. Vercel holds "
                      "GROQ_API_KEY as a write-only Secret (not readable "
                      "via tooling); no key in env, no HF token. Needs a "
                      "free Groq key (console.groq.com) to run "
                      "training/synthetic/expand_groq.py, which does not "
                      "exist yet.",
            "effect": "template bank (720) and hand-written + injected "
                      "code-mixed pairs (1,070) are built without any LLM. "
                      "Groq 5-10x paraphrase expansion is pending the key.",
        },
    }
    def_path = os.path.join(HERE, "mix-cycle1.json")
    with open(def_path, "w", encoding="utf-8") as f:
        json.dump(definition, f, indent=2, ensure_ascii=False)
    print(f"top-up mix: {len(mix)} rows "
          f"({len(general)} general + {len(targeted_topup)} targeted, "
          f"targeted share {share:.2%}) -> {out_path}")
    print(f"held back {len(codemix) - codemix_topup_n} codemix pairs "
          f"for the medium run")
    print(f"mix definition -> {def_path}")


if __name__ == "__main__":
    main()
