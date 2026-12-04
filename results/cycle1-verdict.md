# Cycle-1 top-up verdict — NOT KEPT

Run: Colab T4, Dec 3 11:41 p.m. – Dec 4 12:18 a.m. EST (~37 min, 8.2 min training).
Mix: 7,932 pairs (6,346 general + 1,586 targeted, 19.99%), 1 epoch, LoRA r=16, lr 2e-4.
Loss 8.649 -> ~6.9, final train_loss 7.122. Adapter: Drive `jusTalk-lora/lora-cycle1`
(account used was tumma.rakesh@gmail.com — already signed in — not rakesh.tumma13).
Eval files: `results/eval-flores-cycle1.json`, `results/eval-probe-cycle1.json`
(verified from Drive downloads; numbers match the Colab report).

## Flores (200 rows, 25/direction)

- Base: chrF 55.78, BLEU 28.44
- Adapter: chrF 55.33, BLEU 28.16 (chrF -0.45, BLEU -0.28)
- Bar was chrF +1. **Not met — overall slightly down (noise/slight regression).**
- Per direction: hi->en best gain (62.96 -> 64.38 chrF); en->te notable regression
  (57.31 -> 54.80 chrF, BLEU 23.45 -> 18.13); gu->en down (67.65 -> 65.88).

## Probes (18 rows)

- en->hi "Good morning..." FIXED: base "subah ki sair" (morning walk) ->
  adapter "suprabhat, aap kaise hain? baithak das baje shuru hoti hai."
- gu->en "how are you" NOT fixed: base and adapter both "Hello, why are you?"
- Code-mixed "Meeting kal hai..." improved both directions (en->hi and en->te).
- Most other probes unchanged; small gains (te->en "a report" -> "the report").

## Verdict

Keep rule was: Flores chrF +1 AND flagship probes fixed without breaking working
sentences. Neither half met. **Adapter NOT kept, no merge/packaging.**
The medium 50k run stays gated — cycle 1 did not prove a gain.

## Next levers (his call)

1. Cycle 2 with a different mix — e.g. more te data / lower targeted share /
   different LR, to fix the en->te regression while keeping the greeting gains.
2. Target the gu->en "how -> why" error specifically with more gu->en pairs.
3. Pause training, settle the speed gate (WebGPU bench) first.
