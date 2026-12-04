# Targeted data plan — greetings + code-mixing (only if the full-run eval is noise)

**Status: CYCLE 1 VERDICT — NOT KEPT (Dec 4, 12:26 a.m.): Flores chrF
55.78 → 55.33, en→te regressed, gu→en how→why NOT fixed. Verdict in
`results/cycle1-verdict.md`. CYCLE 2 BUILT Dec 4 — spot-check APPROVED Dec 4, 10:22 a.m. EST ("Spot check is ok"); Colab run completed Dec 4, ~11:09 a.m. EST. **CYCLE-2 VERDICT — NOT KEPT (Flores chrF 55.78 → 55.50; both flagship probes unfixed; see `results/cycle2-verdict.md`). Training is PARKED — two cycles, no gain; the medium run stays gated on a cycle proving a gain.****
The user approved the cycle-1 24 sampled pairs ("1 is ok"). The Colab notebook
(`training/finetune-colab.ipynb`) is adapted for the cycle-1 mix (7,932 rows,
LoRA r=16, lr 2e-4, 1 epoch; adapter → Drive `jusTalk-lora/lora-cycle1`,
evals → `eval-flores-cycle1.json` / `eval-probe-cycle1.json`). The training
itself has NOT run: this environment has no GPU and Colab needs an interactive
browser session with his Google sign-in + Drive mount. Launch path: open the
notebook in Colab (colab.research.google.com/github/Rtumma756/jusTalk-local-model/blob/main/training/finetune-colab.ipynb),
set Runtime → T4 GPU, Run all. After the run, copy the two eval JSONs from
Drive into `results/` and apply the keep bar (Flores chrF +1 and probe fixes)
before any merge or packaging.
The 5,800-pair Colab run changed nothing (chrF −0.25, probe errors
unchanged), so cycle 1 was built as planned. Counts below are actuals from
`training/synthetic/build_synthetic.py`; nothing here has been trained on.

## Cycle 1 — what exists now

| Set | File | Pairs | How made |
|---|---|---|---|
| Greetings | `training/data/synthetic_greetings.jsonl` | **720** (60 templates × 12 directions) | hand-written bank, verified; anchor-checked (morning ≠ walk, how ≠ why) |
| Code-mixed | `training/data/synthetic_codemix.jsonl` | **1,070** (360 template + 540 slot variants + 59 inject-indic + 111 inject-en) | hand-written + slot substitution + deterministic injection from `train.jsonl` |
| Top-up mix | `training/data/mix-cycle1-topup.jsonl` | **7,932** (6,346 general + 1,586 targeted, 19.99%) | `training/build_mix.py`; 204 codemix pairs held back for the medium run |
| Spot-check | `training/synthetic-spotcheck-cycle1.md` | **24 sampled pairs** | the user's gate — check before any training consumes these |

Mix definition: `training/mix-cycle1.json` (top-up built; medium run =
full 1,790 targeted + 50k general, definition only — 50k set not built yet).
Builders: `training/synthetic/build_synthetic.py` (anchor + script + probe
checks enforced in code), `training/build_mix.py` (≤20% rule asserted).
**Groq expansion: BLOCKED — no key reachable.** Vercel's GROQ_API_KEY is a
write-only Secret (not readable via tooling); no key in env, no HF token.
Script ready: `training/synthetic/expand_groq.py` (dry-run verified; fails
cleanly without a key). Needs a free Groq key from console.groq.com — then
it paraphrases each greeting template 5× (~3,600 pairs before anchor
filtering). **Spot-check approved Dec 3, 11:38 p.m. EST — gate cleared; training launch pending Colab execution (see Status).**

## Cycle 2 — built Dec 4, 2026, awaiting spot-check approval

Cycle-1 verdict (NOT kept) drove three mix changes:

| Change | Cycle 1 | Cycle 2 |
|---|---|---|
| Targeted share | 19.99% (1,586 / 7,932) | **10.50% (880 / 8,378)** |
| General Telugu rows | 3,146 | **4,298 (+36.6%)** — en→te 800→1,200, te→en 800→1,200, hi↔te 773→949/dir |
| gu→en how→why fix | none (probe still failed) | **200 contrast pairs** (160 how + 40 why) |

| Set | File | Pairs | How made |
|---|---|---|---|
| How/why contrast | `training/data/synthetic_how_gu_en.jsonl` | **200** (160 how + 40 why) | hand-written templates + slot substitution, `training/synthetic/how_gu_en.py`; anchor checks in code (target has how/why, never the other; source has kem/kevi-rite/kevo vs sha-mate; no probe leakage). Note: Gujarati `kem` is ambiguous — it means "why" with action verbs — so kem appears only with stative cho/che; manner always uses `kevi rite`. Minimal pairs (same stem, kevi-rite vs sha-mate) are the contrast. |
| Extra general Telugu | `training/data/extra_general_te.jsonl` | **1,152** (800 Samanantar + 352 FLORES) | `training/build_extra_general_te.py`: Samanantar te streamed past cycle 1's first 800/dir, next 400/dir (dedup vs train.jsonl is the skip); FLORES-dev hi↔te remainder at a relaxed 40-word cap (cycle 1 used the 3–30-word lines; 176/dir remain). No eval overlap (asserted). |
| Greetings (in mix) | `training/data/synthetic_greetings.jsonl` | **240** (20/dir) | subset of the cycle-1 bank; 9 pairs overlapping the how bank dropped (dedup) and backfilled per direction; morning anchor forced for en→hi/te/gu |
| Code-mixed (in mix) | `training/data/synthetic_codemix.jsonl` | **440** | fresh shuffle (seed 23), first 440 |
| Top-up mix | `training/data/mix-cycle2-topup.jsonl` | **8,378** (7,498 general + 880 targeted, 10.50%) | `training/build_mix_cycle2.py` (≤12% rule asserted; no duplicates, no probe/eval overlap asserted) |
| Spot-check | `training/synthetic-spotcheck-cycle2.md` | **24 sampled pairs** | 8 how/why + 6 extra-Te general + 5 codemix + 5 greetings (seed 23) — the user's gate, check before any training consumes them |
| Mix definition | `training/mix-cycle2.json` | counts + shares | exact per-direction general counts (en→te 1,200, te→en 1,200, hi→te 949, te→hi 949) |

Not in this mix: the 2,578 Groq-expanded greetings (medium run only);
630 held-back code-mixed pairs. Config unchanged from cycle 1 (LoRA r=16,
lr 2e-4, 1 epoch) — the mix is the variable under test, not the
hyperparameters. The notebook is adapted for cycle 2 (data → mix-cycle2-topup.jsonl, adapter → Drive `jusTalk-lora/lora-cycle2`); Colab run completed Dec 4, ~11:09 a.m. **Verdict: NOT KEPT — Flores chrF 55.78 → 55.50, en→te worse than cycle 1 (54.67 vs 54.80), both flagship probes unfixed; see `results/cycle2-verdict.md`. Training is parked.**

## Cycle-2 verdict — NOT KEPT (Dec 4, ~11:09 a.m.)

Two cycles, no gain. The mix changes (targeted share 19.99% → 10.50%, general
Telugu +36.6%, 200 gu→en how/why contrast pairs) did not move the errors:
en→te regressed further, gu→en "how are you" still renders "why are you",
and en→hi "Good morning" regressed back to "morning walk" (it was fixed in
cycle 1). 1-epoch LoRA r=16 on ~8k rows is not moving these errors. Training
is parked; the medium 50k run stays gated on a cycle proving a gain. Resume
only if a genuinely different lever is tried (more epochs, higher rank, or a
different training approach) — not another top-up mix at the same scale.

## The two gaps, precisely

1. **Greetings / small talk.** Narrow, lexical errors on the highest-frequency
   sentences in a call: en→hi "Good morning" → "morning walk"; gu→en
   "how are you" → "why are you". These are template-able — a few hundred
   correct pairs teach the pattern.
2. **Code-mixed speech.** Real calls mix English nouns/verbs into Hindi /
   Telugu / Gujarati sentences ("Meeting kal hai, please join on time").
   NLLB handles one language at a time; mixed input garbles. No public
   parallel corpus exists at scale for this.

## Synthetic data — how it is made (no public corpus needed)

### A. Greetings + small talk (~500–2,000 pairs)

- **Template bank, hand-written and verified:** ~60 opening/small-talk
  templates per direction (good morning/afternoon/evening, how are you,
  how is work/family, nice to meet you, see you tomorrow, take care, …)
  × 6 en↔hi/te/gu directions + hi↔te/gu pairs. Templates are written with
  their correct translations — not generated by the model being fixed.
- **Groq expansion (free):** gpt-oss-120b via the Groq API (same key family
  as the JusTalk fallback) paraphrases each template 5–10× (different
  names, times, meeting contexts) and translates. Every generated pair is
  checked against the template's known-correct translation for the anchor
  words (morning ≠ walk; how ≠ why).
- **Human spot-check:** 20–30 random pairs checked by the user (he speaks
  the languages) before training. A bad synthetic pair teaches a bad
  translation — this gate is not skippable.

### B. Code-mixed pairs (~1,000–3,000 pairs)

- **Injection method (deterministic):** take clean en↔hi/te/gu pairs and
  inject the mixing the way real speakers do it — keep the matrix language
  and embed English nouns/verbs ("meeting", "report", "deadline", "call",
  "tomorrow"), or take English sentences and swap in Latin-script Hindi /
  Telugu discourse words ("kal", "aaj", "please", "na"). Source = mixed,
  target = clean target-language text. This is mechanical and verifiable:
  the target is the original clean translation, unchanged.
- **Groq generation (free):** gpt-oss-120b generates natural code-mixed
  source sentences + clean targets for everyday call situations (scheduling,
  status updates, asking for documents). Same human spot-check as above.
- **Risk, stated plainly:** synthetic code-mixing may not match real speech
  patterns (real mixing is messier than templates). The probe sentences are
  the judge — if they don't improve, the synthetic mix was wrong, not the
  idea.

## Training with the new data

- **Mix:** targeted pairs (1,500–5,000) + general Samanantar pairs
  (5,800–50,000). Targeted data alone would overfit greetings and forget
  general translation; keep targeted ≤ ~20% of the mix.
- **Config change:** LoRA r=8 → r=16 (or r=32 for the big run); lr 2e-4;
  1 epoch. `prepare_data.py` gains a `--synthetic` input and
  `train.py` gains `--lora-r` (already exists) — no new training code.
- **Bigger general run (the other lever):** raise Samanantar from 800/dir
  to 5k–50k/dir. Published precedent: 382k pairs, 1 epoch, T4, < 2 h.
  Our measured step cost on T4 (5,800 pairs in ~7 min) extrapolates to
  ~1–2 h for 50k pairs, ~4–8 h for 382k. Colab free sessions cap at ~12 h
  and can disconnect; checkpoints every 30 steps land in Drive, so an
  interrupted run still leaves a usable adapter.

## Time / cost

| Run | Data | Hardware | Rough time | Cost |
|---|---|---|---|---|
| Targeted-only top-up | ~2k targeted + 5.8k general | T4 (Colab) | < 1 h | $0 |
| Medium | ~5k targeted + 50k general, r=16 | T4 | 1–2 h | $0 |
| Serious | ~5k targeted + 382k general, r=32 | T4 | 4–8 h (may need 2 Colab sessions) | $0 |

All $0 (free Colab / Kaggle T4). The cost is wall-clock time and the human
spot-check, not money.

## What needs a go-ahead before launching

- **Which run** (top-up / medium / serious) — the bigger the run, the more
  Colab time and the more it matters if Colab disconnects mid-run.
- **The synthetic pairs themselves** — the user spot-checks a sample before
  any training consumes them.

## What this plan does NOT fix

- **Speed.** Training changes nothing about latency (same 600M forward
  pass). The p50 < 3 s bar is a WebGPU question, not a training question.
- **STT script.** Whisper romanizing hi/te/gu is a separate fix (ASR choice
  or normalisation), untouched by translation training.
- **Licences.** Samanantar + NLLB are CC-BY-NC — fine for free JusTalk, not
  for a paid product. Synthetic pairs generated by Groq inherit Groq's terms;
  check before commercial use.

## Spot-check log

- **Cycle 1 (top-up mix, 7,932 rows):** approved Dec 3, ~11:38 p.m. (user: "1 is ok").
- **Expanded greetings (Groq paraphrase, 2,578 pairs, `training/data/synthetic_greetings_expanded.jsonl`):** APPROVED Dec 4, ~12:21 a.m. (user: "4 is good"). Cleared for the medium run — which still only happens if a cycle proves a gain (Flores chrF +1 AND flagship probes fixed; cycles 1 and 2 both failed).
- **Cycle 2 (top-up mix, 8,378 rows, `training/synthetic-spotcheck-cycle2.md`):** BUILT Dec 4 — **approved Dec 4, 10:22 a.m. EST ("Spot check is ok").** Colab run completed Dec 4, ~11:09 a.m. **Verdict: NOT KEPT** (Flores chrF 55.78 → 55.50; both flagship probes unfixed). Training parked.
