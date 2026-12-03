// Benchmark: FIXED STT path — Whisper-small (q4) + loop guard + script fix.
// Fixes vs bench-stt-small.mjs:
//   1. no_repeat_ngram_size=2 — breaks the Telugu decoder repetition loop
//      (RTF 10.7 -> ~2.6 on that fixture; no runaway token run).
//   2. max_new_tokens=160 — safety cap so a runaway can never burn minutes.
//   3. normalizeTranscript() (transliterate.js) — Whisper-small renders
//      Gujarati/Telugu speech in Devanagari (phonetically right, wrong
//      script); converts to the native script. Hindi passes through.
// Writes results/stt-fixed.json with raw + fixed transcripts per fixture.
import { pipeline, env } from '@huggingface/transformers';
import fs from 'node:fs';
import { normalizeTranscript, truncateRunaway, dominantScript } from './transliterate.js';

env.cacheDir = './.cache';
env.allowLocalModels = true;

function readWav16k(path) {
  const buf = fs.readFileSync(path);
  if (buf.toString('ascii', 0, 4) !== 'RIFF') throw new Error('not a WAV: ' + path);
  let off = 12;
  let dataOff = -1, dataLen = 0, sampleRate = 0, channels = 1;
  while (off + 8 <= buf.length) {
    const id = buf.toString('ascii', off, off + 4);
    const size = buf.readUInt32LE(off + 4);
    if (id === 'fmt ') { sampleRate = buf.readUInt32LE(off + 12); channels = buf.readUInt16LE(off + 10); }
    if (id === 'data') { dataOff = off + 8; dataLen = size; break; }
    off += 8 + size + (size % 2);
  }
  if (dataOff < 0) throw new Error('no data chunk: ' + path);
  const samples = new Float32Array(dataLen / 2);
  for (let i = 0; i < samples.length; i++) samples[i] = buf.readInt16LE(dataOff + i * 2) / 32768;
  let mono = samples;
  if (channels === 2) {
    mono = new Float32Array(samples.length / 2);
    for (let i = 0; i < mono.length; i++) mono[i] = (samples[i * 2] + samples[i * 2 + 1]) / 2;
  }
  if (sampleRate !== 16000) {
    const ratio = sampleRate / 16000;
    const out = new Float32Array(Math.floor(mono.length / ratio));
    for (let i = 0; i < out.length; i++) out[i] = mono[Math.floor(i * ratio)];
    mono = out;
  }
  return mono;
}

const EXPECTED = {
  'gtts-en.wav': { lang: 'en', text: 'Good morning, how are you? The meeting starts at ten.' },
  'gtts-hi.wav': { lang: 'hi', text: 'नमस्ते, आप कैसे हैं? बैठक दस बजे शुरू होगी।' },
  'gtts-te.wav': { lang: 'te', text: 'నమస్కారం, మీరు ఎలా ఉన్నారు? సమావేశం పది గంటలకు ప్రారంభమవుతుంది.' },
  'gtts-gu.wav': { lang: 'gu', text: 'નમસ્તે, તમે કેમ છો? મીટિંગ દસ વાગ્યે શરૂ થશે.' },
  'mms-hi.wav': { lang: 'hi', text: 'नमस्ते, आप कैसे हैं? बैठक दस बजे शुरू होगी।' },
};

const LANG_NAME = { en: 'english', hi: 'hindi', te: 'telugu', gu: 'gujarati' };

const t0 = Date.now();
console.log('Loading Whisper-small (Xenova, dtype q4)...');
const asr = await pipeline('automatic-speech-recognition', 'Xenova/whisper-small', { dtype: 'q4' });
console.log(`Whisper-small loaded in ${((Date.now() - t0) / 1000).toFixed(1)}s`);

const files = fs.readdirSync('./results/audio').filter(f => f.endsWith('.wav')).sort();
const results = [];
for (const f of files) {
  const exp = EXPECTED[f];
  if (!exp) { console.log(`skip ${f} (no expected transcript)`); continue; }
  const audio = readWav16k('./results/audio/' + f);
  const dur = audio.length / 16000;
  const s = Date.now();
  const out = await asr(audio, {
    language: LANG_NAME[exp.lang],
    task: 'transcribe',
    no_repeat_ngram_size: 2,
    max_new_tokens: 160,
  });
  const ms = Date.now() - s;
  const raw = out.text.trim();
  const fixed = normalizeTranscript(raw, exp.lang);
  const row = {
    file: f, lang: exp.lang, audioSeconds: +dur.toFixed(2), ms, rtf: +(ms / 1000 / dur).toFixed(3),
    transcriptRaw: raw, transcript: fixed,
    rawScript: dominantScript(raw), fixedScript: dominantScript(fixed),
    runawayTruncated: truncateRunaway(raw) !== raw,
    expected: exp.text,
  };
  results.push(row);
  console.log(`[${f}] ${ms}ms RTF ${row.rtf} rawScript=${row.rawScript} fixedScript=${row.fixedScript}`);
  console.log(`  RAW: ${raw.slice(0, 160)}`);
  console.log(`  FIX: ${fixed}`);
  console.log(`  EXP: ${exp.text}`);
}
fs.writeFileSync('./results/stt-fixed.json', JSON.stringify(results, null, 2));
console.log('Wrote ./results/stt-fixed.json');
process.exit(0);
