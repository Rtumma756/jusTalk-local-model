# Cycle-2 top-up verdict — NOT KEPT

Run: Colab T4, Dec 4, completed ~11:09 a.m. EST.
Mix: 8,378 pairs (7,498 general + 880 targeted, 10.50%), 1 epoch, LoRA r=16, lr 2e-4.
Adapter: Drive `jusTalk-lora/lora-cycle2`
(account used was tumma.rakesh@gmail.com — already signed in).
Eval files: `results/eval-flores-cycle2.json`, `results/eval-probe-cycle2.json`,
`results/probe-cycle2-sidebyside.txt`
(verified from Drive downloads; numbers match the Colab report exactly).

## Flores (200 rows, 25/direction)

- Base: chrF 55.78, BLEU 28.44
- Adapter: chrF 55.50, BLEU 28.08 (chrF -0.28, BLEU -0.36)
- Bar was chrF +1. **Not met — overall slightly down again.**
- Per direction (chrF / BLEU, base -> adapter):
  - en->te: 57.31 / 23.45 -> 54.67 / 18.40 (chrF -2.64, BLEU -5.05) — worst regression
  - te->en: 57.53 / 31.52 -> 56.99 / 30.27
  - en->hi: 45.44 / 20.26 -> 46.66 / 21.95
  - hi->en: 62.96 / 35.94 -> 64.20 / 38.16 — best gain
  - gu->en: 67.65 / 43.44 -> 65.49 / 43.05
  - en->gu: 57.16 / 27.71 -> 56.26 / 26.88
  - hi->te: 47.55 / 15.59 -> 50.13 / 16.24
  - te->hi: 50.79 / 26.05 -> 50.14 / 26.12

## Probes (18 rows)

- en->hi "Good morning, how are you? The meeting starts at ten o'clock."
  NOT fixed: base and adapter both "सुबह की सैर" (morning walk).
  (Cycle 1 had fixed this; cycle 2 lost the fix.)
- gu->en "how are you" NOT fixed: base and adapter both "Hello, why are you?"
- Code-mixed "Meeting kal hai..." fixed in both directions (en->hi and en->te):
  base garbled -> adapter correct ("बैठक कल है", "మీటింగ్ కాల్ హే").
- Small wins: te->en "at ten" -> "at ten o'clock"; en->gu "Good morning" ->
  "શુભ સવાર".

## Verdict

Keep rule was: Flores chrF +1 AND flagship probes fixed without breaking working
sentences. Neither half met — overall chrF down, and both flagship errors
unfixed (one regressed from its cycle-1 fix). **Adapter NOT kept, no
merge/packaging.** The medium 50k run stays gated — cycle 2 did not prove a gain.

## Observations

- More general Telugu data made en->te slightly WORSE than cycle 1
  (chrF 54.80 -> 54.67, BLEU 18.13 -> 18.40): the targeted-share cut and the
  extra te rows did not repair the cycle-1 en->te regression; the regression
  is not a data-quantity problem at this scale.
- The 200 targeted gu->en how/why contrast pairs did not fix the probe errors:
  gu->en "how are you" still renders "why are you" in both base and adapter,
  and en->hi "Good morning" regressed back to "morning walk". 1-epoch LoRA
  r=16 on ~8k rows is not moving these errors — the adapter is too weak, or
  these errors need a different lever (more epochs, higher rank, or a
  different training approach) than another top-up mix at the same scale.
- Training is parked: two cycles, no gain. Resume only if a genuinely
  different lever is tried.
