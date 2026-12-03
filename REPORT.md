# JusTalk Local Model — evaluation report

**Date:** Dec 3, 2026 · **Measured on:** this VM — 4 shared AMD EPYC cores, no GPU, ~5 GB RAM free during tests · **Runtime:** transformers.js v3.8.1 (ONNX Runtime, CPU/WASM) · **Languages:** English, Telugu, Hindi, Gujarati

## Verdict

**Keep as a standalone offline/text fallback. Do NOT integrate into JusTalk's live call path yet.**

The stack works end-to-end and has genuinely no cap, no key, no quota, no bill — the "full free" promise holds. But on CPU it is too slow and too error-prone for live calls: ~5.6 s median per translated turn (guardrail is p50 < 3 s), real meaning errors on everyday sentences, code-mixed speech garbled, and local speech recognition renders Telugu/Hindi/Gujarati in the wrong script. Its honest fit today is **offline typed-text translation** (type → translate, no network) for when Gemini and Groq are both down — not live voice calls.

## What was built

- `index.html` — working in-browser demo (Whisper-tiny + NLLB-200 + Kokoro/phone TTS). Open it in a browser; first load downloads ~1.1 GB of models, cached after.
- `bench-translate.mjs` — NLLB-200-distilled-600M text translation benchmark (18 translations, 8 directed pairs + code-mixed).
- `bench-stt.mjs` / `bench-stt-base.mjs` — Whisper-tiny vs Whisper-base transcription on the same audio fixtures.
- `bench-tts.mjs` — Kokoro-82M + MMS-TTS-Hindi synthesis benchmark.
- `bench-warmload.mjs` — cache-hit (2nd open) model load times.
- `gen-fixtures.py` — test-audio generation via gTTS (fixtures only, not part of the runtime).
- `results/*.json` — raw measured output.

## Measured numbers

### Model download sizes (ONNX files on disk)

| Model | Size | Role |
|---|---|---|
| NLLB-200-distilled-600M (q8) | 895 MB (476 MB decoder + 419 MB encoder) | translation |
| Whisper-tiny (q4) | 96 MB | speech-to-text |
| Whisper-base (q4) | 139 MB | speech-to-text (comparison) |
| MMS-TTS Hindi (fp32) | 114 MB | text-to-speech |
| **Full stack (NLLB + tiny + MMS-hin)** | **~1.1 GB first download** | |
| transformers.js + onnxruntime (Node) | 256 MB | runtime (browser uses the 888 KB CDN WASM build instead) |

### Load times

| Model | Cold (incl. download) | Warm (cached, 2nd open) |
|---|---|---|
| NLLB-200 q8 | 167 s | 11.9 s |
| Whisper-tiny q4 | 37 s | 2.2 s |
| Whisper-base q4 | 42 s | — |
| MMS-TTS-hin | 27 s | 1.8 s |

### Translation — NLLB-200-distilled-600M (q8, CPU)

18 short-sentence translations: **median 5.6 s, mean 5.5 s, min 3.3 s, max 9.2 s** per turn. Guardrails p50 < 3 s / p95 < 6 s: **fail** (p50 5.6 s, p95 9.2 s). A live turn would cost STT (~0.5 s) + translation (~5.6 s) + TTS (~0.6× audio length) ≈ **7 s+ per turn on this CPU**. Research notes WebGPU cuts NLLB to ~0.5–1 s, but the translation pipeline on WebGPU was reported crashy in early 2026 — untested here.

### Translation quality (meaning and essence, not just words)

Mostly good on clean sentences — but with real errors:

| Pair | Input | Output | Judgement |
|---|---|---|---|
| en→hi | Good morning, how are you? … | सुबह की **सैर**, आप कैसे हैं? … | ❌ "Good morning" became "morning **walk**" |
| gu→en | નમસ્તે, તમે કેમ છો? … | Hello, **why are you?** … | ❌ "how are you" became "why are you" |
| en→te | Good morning … | గుడ్ మార్నింగ్, మీరు ఎలా ఉన్నారు? … | ✓ meaning kept (transliterated greeting) |
| en→te | Please send me the report … | రేపు సాయంత్రం **నాకైనా** నివేదిక పంపండి … | ~ awkward ("to me even") but understandable |
| en→gu | Good morning … | સુપ્રભાત, તમે કેવી રીતે છો? … | ✓ good |
| te→en, hi→en, gu→en (report sentence) | … | Please send me (a) report by tomorrow evening. | ✓ good |
| hi→te, te→hi | … | … | ✓ good |
| en→hi (code-mixed) | Meeting kal hai, please join on time. | **कल हैई**, कृपया समय पर शामिल हों। | ❌ "Meeting" dropped, "हैई" garbled |
| en→te (code-mixed) | Meeting kal hai, please join on time. | **కల హే**, దయచేసి సమయానికి చేరండి. | ❌ "Meeting kal hai" mangled |

Code-mixed speech (English + Hindi/Telugu in one sentence — how real calls actually sound) is the weak spot. NLLB handles one language at a time; mixed input garbles.

### Speech-to-text — Whisper on CPU

Fast: **RTF 0.25–0.70** (2–4 s to transcribe 4–7 s of audio) for both tiny and base. English is perfect. **Indian languages are the problem — script, not speed:**

- **Whisper-tiny:** renders everything in Latin script. Telugu "నమస్కారం, మీరు ఎలా ఉన్నారు?" → "namaskaram, mirror yala unaru, …" (phonetically close, misspelled). Hindi → "Namaste, you kesei hai, bethak das ba jishuru hogi" (readable Hinglish, sloppy). Gujarati → "Namaste, Tamay Gameshow, …" (badly mangled).
- **Whisper-base:** *worse* for display — script confusion. Hindi came out in **Urdu script** (نمستے آپ کیسے ہیں …). Telugu came out as a mix of **Tamil + Urdu + Telugu** scripts in one sentence. Unusable as translation input without a script-normalisation step.

Bigger Whisper ≠ better here. Local STT needs either whisper-small/medium (untested, larger/slower) or a dedicated Indic ASR before it can feed translation.

**Dec 3 fix (measured, `results/stt-script-fix.md`):** Whisper-small + loop guard
(`no_repeat_ngram_size: 2`, `max_new_tokens: 160`) + script normalisation
(`transliterate.js`, Devanagari→Gujarati/Telugu offset map) now ships in
`index.html`. Native-script share on the fixtures: tiny 0%, base 0%, small 50%,
**small+fix 100%**. Word recall: gu 0%→55.6%, te 0%→12.5% word-exact
(~70% char-level), hi 56–78% (run variance). End-to-end through NLLB:
greeting + time survive in 4/4 fixtures; the meeting clause is still wrong
in 3/4 — the remaining blocker is small's **phonetic** accuracy (consonant
confusions), not the script. Cost: small is 289 MB and RTF 2.3–3.8 on this
CPU (vs tiny 0.25–0.54) — too slow for live turns without WebGPU.

### Text-to-speech

- **MMS-TTS Hindi:** works, RTF 0.63 (faster than real-time), 114 MB, intelligible but robotic.
- **Kokoro-82M: BLOCKED.** The `onnx-community/Kokoro-82M` repo returns "Unauthorized access" — it is gated and needs a Hugging Face account/token. Not a free drop-in despite the docs.
- **Telugu/Gujarati TTS: does not exist in transformers.js.** Xenova ships MMS-TTS for eng, rus, hin, yor, spa, fra, ara, ron, vie, deu, kor, por — **no te, no gu**. The demo falls back to the phone's own voices (`speechSynthesis`) for te/gu, which is the only on-device option for those two languages today. (Server-side, Piper TTS has te/gu voices and is MIT-licensed — untested here.)

## Path (b) — self-hosted server (SeamlessM4T-v2 / faster-whisper + NLLB + Piper)

**Evaluated, not run.** Reasons: SeamlessM4T-v2-large is an 8.6 GB download needing ~5–6 GB RAM (fp16); this VM has 7.7 GB total and no GPU, and Meta's own docs say CPU inference is "very slow" and a CUDA GPU is "strongly recommended". Published numbers: on an M2 Pro *with* GPU acceleration, RTF 0.13 (~0.7 s for 5 s of audio); SeamlessStreaming targets ~2 s latency but is a research model that needs a GPU. It is also **CC-BY-NC 4.0** (non-commercial), has no browser path, and needs a server that is always on. A server cascade (faster-whisper + NLLB + Piper) would be faster than the browser stack (CTranslate2 int8 beats ONNX WASM) but inherits the same two core problems — NLLB latency and Whisper script confusion — while adding hosting. Not worth building until the model problems are solved.

## Licenses (matters if JusTalk ever charges)

- NLLB-200: **CC-BY-NC 4.0 — non-commercial.** Free for personal use; cannot be in a paid product.
- Whisper: MIT/Apache — fine. MMS-TTS models: CC-BY-NC. Kokoro: Apache 2.0 (but gated ONNX build). Piper: MIT.
- SeamlessM4T: CC-BY-NC 4.0.

## Hardware it realistically needs

- **This prototype (CPU):** 4 cores, ~2 GB free RAM, ~1.1 GB download once. Works, but ~7 s/turn.
- **For live calls:** a phone/desktop with WebGPU (NLLB ~0.5–1 s/turn claimed, needs verification on a real phone) **plus** a fixed STT story for te/hi/gu. Without both, it stays a text fallback.
- **Server path:** a GPU box (16 GB VRAM for SeamlessM4T-large) or a Mac with Apple Silicon + MPS.

## Training track — what happened (Dec 3, 2026)

A LoRA fine-tune pipeline was built (`training/`, see `training/TRAINING.md`):
base `facebook/nllb-200-distilled-600M`, LoRA r=8 on `q_proj`/`v_proj`
(1,179,648 trainable params, 0.19%), data = 6,346 pairs (Samanantar 800/dir × 6
en↔hi/te/gu + FLORES-200 dev 773 hi↔te), eval = FLORES-200 devtest (800 rows)
+ the 18 probe sentences.

**The honest headline: CPU training of this model is not realistic, and the
small run that did complete changed nothing measurable.**

- **Step cost (measured): ~65–115 s per optimizer step** (batch 2 × accum 4) on
  4 shared CPU cores, fp32 + gradient checkpointing. The 960-example run
  (120 steps) extrapolates to **~3.7 h**; the full 5,800-example run to
  **~22 h on CPU**. A T4 GPU does the same epoch in < 2 h (published precedent).
- **First attempt (960 examples) was killed by a runtime restart at ~48 min**
  with no adapter saved (no checkpoint had been reached yet — `save_steps=30`
  had not fired). The retry run added step checkpoints so an interrupted run
  still leaves a usable adapter.
- **Completed run: 120 examples, 15 optimizer steps, lr 2e-4, 20.5 min.**
  Final loss 8.59 (from 8.90 at step 10 — barely moved, as expected for 15
  steps). Adapter: `training/output/lora-cpu-small/` (4.7 MB safetensors).
- **Before/after on the 18 probe sentences: 18/18 IDENTICAL.** The adapter
  did not fix — or change — anything, including the two known errors
  ("morning walk", "why are you") and the code-mixed garbling. That is the
  expected outcome for 15 steps on 120 general-domain pairs, and it is reported
  as a null result, not a win.
- **Flores devtest (5/direction, 40 rows), base vs adapter:** base chrF 53.59 /
  BLEU 24.38 vs adapter chrF 53.87 / BLEU 24.62 — delta **+0.28 chrF, +0.24
  BLEU (noise at n=40)**; only 2/40 outputs differ at all (both en→hi, the one
  direction that moved: chrF 49.29 → 51.46). No measurable improvement.
- **Torch vs ONNX cross-check:** the torch base reproduces the ONNX bench
  outputs almost exactly (same errors), confirming the two runtimes agree.

### Packaging status (Dec 3, 2026)

`training/package.py` (merge) is validated: a merge from the Colab adapter
reproduces the adapter's probe outputs exactly on discriminator rows
(en→te "పది గంటలకు", te→en "the report"), while a merge from the CPU
adapter reproduces base — the merge carries whatever adapter it is given.
`training/export_split.py` exports the merged model to ONNX one component
per process in fp16 (encoder 829 MB, decoder 1.46 GB, decoder-with-past
1.40 GB); one-shot export OOMs on a 6 GB box. Encoder quantizes to q8
416 MB with `training/quantize_one.py` (Gather must be in the op list —
it quantizes the 256k×1024 embedding). **Decoder q8 quantization OOMs on
this box even with a minimal script** (1.4 GB proto + output exceeds the
6 GB cgroup); the ~900 MB shippable total needs Colab's 12 GB RAM or a
streaming quantizer. Merge/assemble of the q8 set is therefore pending and
moot until an adapter actually improves quality — no packaging proceeds on
a no-op adapter.

### Colab T4 full run — probe verdict (Dec 3, 2026, ~4:00–4:16 p.m. EST)

The full run (5,800 pairs, 1 epoch, LoRA r=8, T4 GPU, 363 steps, finished
3:12 p.m.) was evaluated locally against the staged adapter
(`training/output/lora-colab-full/`, from Drive `jusTalk-lora/lora-full`) on
the 18 probe sentences — results in `results/eval-probe-colab.json`. The
Colab eval files (`eval-flores.json`, `eval-probe.json`) still had not
landed in Drive as of 4:01 p.m. (~49 min after training), so this local eval
is the verdict, not the notebook's.

**The two flagship errors are NOT fixed:**

| Probe error | Base | Colab adapter |
|---|---|---|
| en→hi "Good morning" | सुबह की **सैर** (morning walk) | सुबह की **सैर** — identical, still wrong |
| gu→en "how are you" | Hello, **why are you?** | Hello, **why are you?** — identical, still wrong |
| en→hi code-mixed "Meeting kal hai" | कल **हैई से मिलना** (garbled, "Meeting" dropped) | कल है, समय पर शामिल हों — less garbled, "Meeting" still dropped |
| en→te code-mixed "Meeting kal hai" | కల హే (mangled) | కల హే — identical, still mangled |

What the adapter *did* change is polish, not fixes: en→te case ending
(పది గంటల → పది గంటలకు), te→en / gu→en article "a report" → "the report"
(2 rows), and minor rewordings in en→hi / en→gu / en→te. 11 of 18 rows are
identical or near-identical. **No visible fix on any of the three named
probe errors — the full T4 run does not move quality where it matters.**

**Flores 200-row verdict (Dec 3, 2026, evening):** base chrF 55.78 / BLEU
28.44 vs merged Colab adapter chrF 55.53 / BLEU 28.17 — delta **chrF
−0.25, BLEU −0.27 (n=200, 25/direction)**. Per-direction deltas are mixed
noise: hi→te +2.81, hi→en +1.40, en→hi +0.65 up; en→te −2.29, te→hi −1.72,
gu→en −1.56 down. **The full T4 run did not improve quality — nominally a
hair worse overall, and neither half of the bar passed** (chrF +1 required;
visible probe fixes required). General-domain LoRA at this scale does not
fix greetings or code-mixing. Results in `results/eval-flores-base150.json`
and `results/eval-flores-merged200.json` (the merged file's run is stored
under the `base` key — eval.py labels the `--base` model that way when no
`--adapter` is passed).

**What this means:** the pipeline is proven end-to-end (data → train →
adapter → eval) and ready for a GPU run, but no CPU run at this scale will
produce a better model. A real fine-tune needs a T4 (free Colab/Kaggle) and
50k+ pairs. Even then, LoRA on general data will not fix greetings or
code-mixing — that needs targeted data that does not exist publicly yet.

## Recommendation

1. **Keep as standalone** (`jusTalk-local-model`, demo + benchmarks). Do not wire into JusTalk's live calls.
2. **Useful now as:** offline typed-text translation when Gemini and Groq are both down — the no-cap promise holds, and text quality on clean sentences is good.
3. **If pursued further, in order:** (a) measure NLLB on a real phone with WebGPU — if it lands under ~1.5 s/turn, latency is solved; (b) fix STT — test whisper-small and/or an Indic ASR (AI4Bharat) and add romanized→native-script normalisation; (c) test Piper TTS for te/gu voices server-side, or accept phone voices; (d) re-test code-mixed input against any new engine; (e) for training: run the full 5,800-pair LoRA on a free T4 GPU, then judge by the Flores + probe deltas — do not spend more CPU hours on it.
4. **Drop** the SeamlessM4T server path unless a GPU appears — CPU cannot do it in real time.
