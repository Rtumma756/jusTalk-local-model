# STT script fix — Dec 3, 2026

## Problem
Whisper rendered Hindi/Telugu/Gujarati speech in the wrong script, which made
it unusable as translation input (NLLB needs native-script text). Measured on
the 5 audio fixtures (`results/audio/`, same sentence in en/hi/te/gu):

| Model (q4) | Size | Native-script share (non-en mean) | What actually happened |
|---|---|---|---|
| tiny | 94 MB | **0%** | 100% Latin romanized for hi/te/gu |
| base | 139 MB | **0%** | Hindi in Urdu script; Telugu Tamil+Urdu mixed; Gujarati Latin |
| small | 289 MB | 50% | Hindi 100% Devanagari ✓; gu/te 100% Devanagari (wrong script, phonetically right); Telugu hit a decoder repetition loop (RTF 10.7) |

## Fix (implemented in `index.html` + `bench-stt-fixed.mjs`)
1. **Whisper-small** replaces tiny as the prototype STT model (`Xenova/whisper-small`, q4).
2. **Loop guard:** `no_repeat_ngram_size: 2` breaks the Telugu repetition loop
   (te RTF 10.73 → 2.26); `max_new_tokens: 160` caps any runaway decode.
3. **Script normalisation** (`transliterate.js`, inlined into `index.html` so the
   single-file prototype still works from `file://`): Devanagari→Gujarati and
   Devanagari→Telugu via a deterministic Brahmi offset map, plus runaway
   truncation (cut at a 4+ repeat of one character). Hindi passes through.

## Before / after (same run, Whisper-small + loop guard)
| Fixture | Before fix (raw) | After fix | Word recall vs expected |
|---|---|---|---|
| gtts-en | correct Latin | unchanged | 90% |
| gtts-gu | 100% Devanagari | **100% Gujarati** | 0% → **55.6%** |
| gtts-hi | 100% Devanagari | unchanged | 66.7% (67–78% across runs) |
| gtts-te | 100% Devanagari + loop | **100% Telugu**, loop gone | 0% → **12.5%** word-exact (~70% char-level) |
| mms-hi | 100% Devanagari | unchanged | 55.6% |
| **Non-en mean native script** | **50%** | **100%** | — |

## End-to-end check (fixed transcript → NLLB → English)
Expected: "Hello, how are you? The meeting starts at ten."
- tiny input: NLLB just echoes the romanized text (0% meaning).
- small fixed: greeting + time survive in **4/4** fixtures; the meeting clause
  is still wrong in 3/4 (gu "will end", te "very busy hour", hi-gtts dropped,
  hi-mms "back to start").

## Honest verdict
The script problem is **solved** (100% correct script on all fixtures).
The remaining blocker is Whisper-small's **phonetic** accuracy on Indic speech
(consonant confusions: b/j, s/sh, r/l) — script conversion cannot repair
misheard sounds. Full-sentence meaning does not yet come through reliably.

## Latency cost (this VM CPU, 1.5 shared cores)
tiny RTF 0.25–0.54; base 0.53–0.70; **small RTF 2.26–3.82** (fixed run).
Small is ~5–7× slower than tiny — too slow for live turns on CPU. Real-time
use needs WebGPU; `bench-webgpu.html` still needs a real phone tap.

## Still open
- Phonetics: try whisper-medium / large-v3-turbo (ONNX exists, untested,
  bigger/slower) or an Indic-fine-tuned Whisper (AI4Bharat/parambharat —
  PyTorch-only, needs an ONNX conversion via optimum first).
- Speed: WebGPU measurement on a real phone.
- Run-to-run decoding variance (hi word recall 67–78%) — treat single-run
  numbers as ±10 pts.
- Files: `transliterate.js`, `bench-stt-fixed.mjs`, `measure-script-fidelity.mjs`,
  `results/stt-small.json`, `results/stt-fixed.json`.
