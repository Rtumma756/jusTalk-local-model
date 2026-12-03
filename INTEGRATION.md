# Backup-engine plan: Local as JusTalk's 4th fallback

**Status: design only — NOT integrated.** The main JusTalk repo (`~/workspace/bhashacall`) is being worked on by another agent in parallel. Integration happens only once this prototype proves viable against the acceptance gates below. Nothing in this document changes the live app.

## Where Local sits

```
Gemini Live (primary)
  └─ fails (quota 1011 / session error) → Groq cascaded fallback (live, Dec 3)
       └─ fails (no key / rate-limited / unavailable) → Web Speech (live, Dec 3)
            └─ fails (unsupported / recognition errors) → LOCAL (this prototype)
```

Local is last, not because it is worst — it is the only engine with **no key, no cap, no network at all** — but because it is the slowest to start (~1.1 GB first download, ~12 s warm load) and the slowest per turn (~7 s on CPU). It is the engine of last resort: when every cloud path is down, a slow local translation beats silence.

Note the asymmetry: Web Speech is **speaker-side** (my mic → peers) while Live/Groq/Local are **receiver-side** (peer's audio → me). Local does not replace Web Speech; it covers the direction Web Speech cannot.

## Interface: mirror CallGroqSession exactly

New file `lib/call-local.ts` in the JusTalk repo. Same shape as `lib/call-groq.ts` (read it — the Groq engine is the template), so the page treats both engines uniformly:

| Groq | Local |
|---|---|
| `CallGroqSession` / `GroqSessionCallbacks` / `GroqState` | `CallLocalSession` / `LocalSessionCallbacks` / `LocalState` |
| `CallGroqSessionOpts { inputStream, audioCtx, sourceLang, targetLang, speakTranslation, callbacks, fetchFn? }` | Same opts, **no `fetchFn`** (nothing to fetch) |
| States `connecting \| listening \| failed \| ended` | Same |
| Failure kinds `no-key \| rate-limited \| unavailable \| unsupported` | `unavailable \| unsupported` only — there is no key to miss and nothing to rate-limit |
| Methods `start()`, `retargetInput(stream)`, `end(reason)`, `debug()` | Same |
| Callbacks `onHeardText`, `onTranslatedText`, `onFailure`, `onStateChange`, `onInterrupted?`, `onTurnPlayed?`, `onDiagEvent?` | Same |
| VAD: `SILENCE_MS 500`, `MIN_TURN_MS 1000`, `MAX_TURN_MS 10000`, `SILENCE_RMS 0.02` | Same constants (same turn boundaries as Live/Groq) |
| Turn flow: MediaRecorder chunks → transcribe → translate → voice-over → `onTurnPlayed` | Same flow, on-device stages (below) |
| Failure budget: 3 consecutive turn failures → session fails | Same |

### Pipeline (on-device, per turn)

```
remote audio (MediaRecorder chunks, 250 ms slices)
  → decode to 16 kHz mono Float32Array (AudioContext)
  → Whisper-tiny (transformers.js, q4, ~96 MB) → heard text
  → NLLB-200-distilled-600M (q8, ~895 MB, + LoRA adapter merged — see Packaging)
      → translated text
  → voice-over (Translated only / Moderated):
      hi → MMS-TTS-hin (on-device, ~114 MB); en/te/gu → speechSynthesis (phone voices)
      (Groq uses Orpheus for en; Local has no key, so en also uses the phone
      unless Kokoro is un-gated — see REPORT.md: Kokoro-82M ONNX is gated)
```

### The one structural difference: a shared model manager

Groq's stages are stateless server calls; Local's models are heavy singletons. One `LocalModelManager` loads Whisper + NLLB (+ MMS) **once per call** and shares them across all peer sessions:

- `ensureLoaded(progress => ...)` — lazy; first call downloads ~1.1 GB (progress via transformers.js `progress_callback`, surfaced in the same status line as the other engines' states), then caches in IndexedDB. Warm load ~12 s (NLLB) + 2 s (Whisper).
- Per-peer `CallLocalSession` instances hold only their `sourceLang/targetLang` and their turn queue; translation calls go through the manager, **serialized across peers** (one NLLB inference at a time — the model is not re-entrant).
- Backpressure: if a peer already has 1 turn queued behind the in-flight one, the older queued turn is dropped and a `quiet-note` diag is posted ("local turn dropped, queue full"). With 4 peers this is the difference between slow and wedged.
- Models stay loaded for the whole call once warm — never unload on engine switch (reload costs 12 s). `end()` on the last Local session keeps the manager warm.
- **Warm-up option:** when the chain reaches Groq, start `ensureLoaded()` in the background (no download on metered connections — check `navigator.connection.saveData` first). If Local is ever needed, it is already warm.

## Page wiring (exact insertion points, `app/page.tsx`)

All references are to the live file as of Dec 3, 2026 — verify line numbers at integration time.

1. **Peer record** (~line 672–681): `translatorKind: "live" | "groq" | "webspeech" | null` → add `"local"`. Add `local: CallLocalSession | null` next to `groq`.
2. **`endLocalFor(peerId)`** — mirror `endGroqFor` (~line 3220): end the session, null the field, clear `translatorKind` when it was `"local"`, re-aggregate live state.
3. **Chain advance** — where Groq's `onFailure` currently advances the kind to `"webspeech"`: advance to `"local"` only when Web Speech is also unavailable/failed for this call (Web Speech is one session per call; Local is per peer). If Web Speech is running, Local waits — the chain is Live → Groq → Web Speech → Local, in that order.
4. **Pre-emption** — `maybeStartTranslatorFor` (~line 3485) already ends the fallback when Live recovers; extend it to end the Local session too (same rule as Groq: Live always wins when it is back). Groq recovering likewise pre-empts Local.
5. **Session lifetime** — mirror `updateWebSpeechSession` (~line 3328): a `updateLocalSession` ends Local sessions when no peer's kind is `"local"`. The **model manager stays warm** (see above).
6. **Diag** — same `noteHeard`/`noteTranslated` pair as Groq, so the p50/p95 guardrails are measured identically. Diag event kind `"local-failed"` on session failure, `quiet-note` for dropped turns / load progress. End-to-end latency (speech → translation) is longer than the generation latency — the README must say so, as the Groq header does.
7. **No new UI.** The existing translator pill shows the engine state; first-load download progress reuses the status line. No diagnostics button, no history UI (backend-only assessment rule).

## Packaging: from LoRA adapter to a browser-loadable model (not done yet)

transformers.js has no PEFT runtime — a LoRA adapter cannot be applied in the browser. The path is:

1. Merge: `PeftModel.from_pretrained(base, adapter).merge_and_unload()` → save merged fp32 model (`training/package.py`, to be written).
2. Export ONNX: `optimum-cli export onnx --model <merged> --task translation` (encoder + decoder).
3. Quantize q8 (same as the base `Xenova/nllb-200-distilled-600M` already used by the prototype).
4. Host the ONNX files where transformers.js can load them — an `onnx-community`-style HF repo or the app's own static hosting — and point the Local manager at that repo id instead of `Xenova/nllb-200-distilled-600M`.
5. Re-run `bench-translate.mjs` against the packaged model (same 18 sentences) to confirm the export did not change outputs.

Until packaging is done, the prototype runs the **base** model only. The training track (TRAINING.md) produces the adapter; packaging turns it into a shippable engine.

## Acceptance gates (all must pass before integration)

1. **Latency:** NLLB per-turn p50 < 3 s on a real phone (WebGPU) — or an explicit product decision to ship Local as a slow last resort with honest UI. CPU numbers today (median 5.6 s) do not pass.
2. **STT script issue fixed or mitigated:** Whisper-tiny romanizes te/hi/gu; base mixes scripts (REPORT.md). Either a better local ASR, or script normalisation, or the heard line is shown romanized with a clear label — decided, not ignored.
3. **Training delta measured:** chrF/BLEU on Flores devtest + the 18 probe sentences, base vs fine-tuned (TRAINING.md). A fine-tune that does not move the probe sentences (incl. the two known errors) is not shipped as "trained".
4. **Packaging done:** merged + exported + quantized model loads in the browser demo and reproduces the bench numbers.
5. **Tests:** engine tests in the repo's harness (405 tests as of Dec 3) covering start/fail/end, turn flow, queue-drop, and pre-emption — mirroring the Groq engine's coverage.

## What this plan deliberately does not do

- No server routes (no key, no `/api/local-*`).
- No changes to Live/Groq/Web Speech code paths.
- No UI changes, no mode changes.
- No background download on metered connections.
