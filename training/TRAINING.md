# Training track: fine-tuning NLLB-200 for JusTalk

**Base model:** `facebook/nllb-200-distilled-600M` (600M params, CC-BY-NC-4.0).
**Method:** LoRA (PEFT) — base frozen, rank-8 adapters on `q_proj`/`v_proj` only.
Full fine-tuning of 600M params is not the plan: it needs ~10× the memory and
risks catastrophic forgetting of the 200-language ability. LoRA is the standard
approach for this size (precedent: an en→kn LoRA on the same base, 382k pairs,
1 epoch, T4 GPU, < 2 h).

## What training is for (and what it is not)

The base model already translates clean sentences well. Its known failures on
JusTalk's sentences are narrow: "Good morning" → "morning walk" (en→hi),
"how are you" → "why are you" (gu→en), and code-mixed input garbled. A general
parallel-corpus fine-tune improves domain fit a little; it is **not** a targeted
fix for those three errors unless the training data contains such patterns.
The honest expectation for a small LoRA is: small chrF gains on Flores, maybe
no visible change on the probe sentences. The eval below measures exactly that.

## Data

| Source | Pairs (this project) | Full size | Licence | Use |
|---|---|---|---|---|
| Samanantar (`ai4bharat/samanantar`) | 800/dir × 6 dirs = 4,800 | 49.6M total; en-hi 10.1M, en-te 4.9M, en-gu 3.1M | CC-BY-NC-4.0 (HF card) | train, en↔hi/te/gu |
| FLORES-200 dev (`facebook/flores`) | 997 hi↔te pairs | 997 sentences/language | CC-BY-SA | train, hi↔te only (Samanantar's HF release is English-centric) |
| FLORES-200 devtest | 100/dir × 8 dirs = 800 | 1,012 sentences/language | CC-BY-SA | held-out eval |
| Probe (18 sentences, `probe_sentences.py`) | 18 | — | ours | before/after comparison, never trained on |

Notes:
- Samanantar is web-mined; quality varies. `prepare_data.py` filters to 3–30
  words, drops URLs and duplicates, and streams (no multi-GB download).
- hi↔te has no Samanantar pairs on HF — Flores dev is the only clean source
  at this scale. The 83.4M Indic–Indic pairs Samanantar mined via pivoting are
  in the v0.3 release on AI4Bharat's download page, not on HF; use those for a
  bigger hi↔te run.
- Code-mixed input (Hinglish/Tanglish in one sentence) has **no public parallel
  corpus** at this scale. Fixing it needs either mined code-mixed data or
  synthetic data (translate the matrix language, keep the embedded words) —
  both are future work, flagged, not faked here.

## Hardware / time

| Run | Data | Hardware | Rough time |
|---|---|---|---|
| CPU proof run (this VM) | 480 pairs, 1 epoch, r=8, batch 2 × accum 8 | 4 shared CPU cores, no GPU | ~15–30 min (measure and record) |
| CPU full run | 5,800 pairs, 1 epoch | same | ~3–5 h (extrapolated — not attempted) |
| GPU full run | 5,800 pairs, 1 epoch, r=8 | T4 (free Colab/Kaggle) | < 1 h |
| GPU serious run | 50k–382k pairs, 1 epoch, r=32 | T4 | 2–8 h (precedent: 382k pairs, < 2 h) |

Memory (CPU proof run): base fp32 2.4 GB + LoRA optimizer states (~10 MB) +
activations with gradient checkpointing, batch 2 — fits in ~4–5 GB. If it OOMs,
drop to batch 1 / accum 16.

## Measured results (Dec 3, 2026 — CPU proof run)

- **Step cost: ~65–115 s per optimizer step** (batch 2 × grad-accum 4, fp32,
  gradient checkpointing, 4 shared CPU cores). The 960-example run (120 steps)
  extrapolates to ~3.7 h; the full 5,800-example file to ~22 h on CPU.
- **Run 1 (960 examples) was killed by a runtime restart at ~48 min** with no
  adapter saved. Lesson recorded in `train.py`: checkpoints every 30 optimizer
  steps now, so an interrupted run still leaves a usable adapter.
- **Run 2 (completed): 120 examples, 15 steps, lr 2e-4, 20.5 min.**
  Loss 8.90 (step 10) → 8.59 (final). Adapter: `training/output/lora-cpu-small/`
  (4.7 MB). Train speed 0.098 samples/s.
- **Probe (18 sentences), base vs adapter: 18/18 identical outputs.** No
  visible change — including no fix for "morning walk", "why are you", or
  code-mixed garbling. Expected for 15 steps; reported as a null result.
- **Flores devtest (5/direction, 40 rows):** base chrF 53.59 / BLEU 24.38 vs
  adapter chrF 53.87 / BLEU 24.62 — delta +0.28 chrF, +0.24 BLEU (noise at
  n=40); only 2/40 outputs differ (both en→hi: chrF 49.29 → 51.46). See
  `results/eval-flores.json`. No measurable improvement.
- **Verdict:** pipeline proven end-to-end; CPU training at this scale does not
  produce a better model. The next training step is a T4 GPU run (free
  Colab/Kaggle), not more CPU hours.

## How to run

```bash
# 1. environment (torch CPU + training stack)
python3 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install transformers peft datasets sacrebleu accelerate sentencepiece
# NOTE: the PyPI torch wheel (539 MB) stalls on this network — use the CPU
# index wheel (209 MB) or `pip download` it first; see README.

# 2. data (streams Samanantar, downloads Flores — a few minutes)
.venv/bin/python training/prepare_data.py        # -> training/data/*.jsonl

# 3. train (CPU proof run)
.venv/bin/python training/train.py --max-examples 480 --out training/output/lora-cpu

# 4. evaluate base vs adapter (Flores devtest + probe)
.venv/bin/python training/eval.py --eval-file training/data/eval_flores.jsonl \
    --adapter training/output/lora-cpu --out results/eval-vs.json
.venv/bin/python training/eval.py --eval-file training/data/probe.jsonl \
    --adapter training/output/lora-cpu --out results/eval-probe.json
```

## How "good" is judged

- **Flores devtest:** chrF (primary — character-level, fair to Indic scripts)
  and BLEU per direction + overall, base vs adapter. A real improvement is
  +1 chrF or more overall; less than that is noise at this data size.
- **Probe (18 sentences):** side-by-side outputs. The fine-tune earns its keep
  only if it visibly fixes (or improves) the known errors — "morning walk",
  "why are you", code-mixed garbling — without breaking the sentences that
  already work.
- **Latency:** the adapter adds no inference cost (same 600M forward pass);
  the merged model has the same ~5.6 s/turn CPU latency as the base. Training
  does not fix latency — only WebGPU or a smaller model does.

## Limits, stated plainly

- A 480-example CPU run is a **pipeline proof**, not a quality result. Do not
  report its chrF delta as a product improvement.
- LoRA on general data will not teach greetings or code-mixing. Targeted data
  is the only fix for those, and it does not exist yet in public form.
- The adapter is not browser-usable until merged + exported to ONNX
  (see INTEGRATION.md, Packaging). Training alone ships nothing.
- All training data and the base model are non-commercial licences (CC-BY-NC).
  A commercial JusTalk would need re-licensed data and a different base.
