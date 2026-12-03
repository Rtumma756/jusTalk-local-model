// Benchmark: local speech-to-text with Whisper-tiny (transformers.js, CPU, q4)
// Transcribes WAV fixtures in ./results/audio/ (16kHz mono PCM) and compares
// against the known source text. Fixtures: see gen-fixtures.py / bench-tts.mjs.
import { pipeline, env } from '@huggingface/transformers';
import fs from 'node:fs';

env.cacheDir = './.cache';
env.allowLocalModels = true;

function readWav16k(path) {
  const buf = fs.readFileSync(path);
  if (buf.toString('ascii', 0, 4) !== 'RIFF') throw new Error('not a WAV: ' + path);
  // find 'data' chunk
  let off = 12;
  let dataOff = -1, dataLen = 0, sampleRate = 0, channels = 1, bits = 16;
  while (off + 8 <= buf.length) {
    const id = buf.toString('ascii', off, off + 4);
    const size = buf.readUInt32LE(off + 4);
    if (id === 'fmt ') { sampleRate = buf.readUInt32LE(off + 12); channels = buf.readUInt16LE(off + 10); bits = buf.readUInt16LE(off + 22); }
    if (id === 'data') { dataOff = off + 8; dataLen = size; break; }
    off += 8 + size + (size % 2); // chunks are word-aligned
  }
  if (dataOff < 0) throw new Error('no data chunk: ' + path);
  const samples = new Float32Array(dataLen / 2);
  for (let i = 0; i < samples.length; i++) samples[i] = buf.readInt16LE(dataOff + i * 2) / 32768;
  // downmix to mono
  let mono = samples;
  if (channels === 2) {
    mono = new Float32Array(samples.length / 2);
    for (let i = 0; i < mono.length; i++) mono[i] = (samples[i * 2] + samples[i * 2 + 1]) / 2;
  }
  // resample to 16k if needed (naive linear)
  if (sampleRate !== 16000) {
    const ratio = sampleRate / 16000;
    const out = new Float32Array(Math.floor(mono.length / ratio));
    for (let i = 0; i < out.length; i++) out[i] = mono[Math.floor(i * ratio)];
    mono = out;
  }
  return mono;
}

// expected transcripts for fixtures (exact source text used to generate them)
const EXPECTED = {
  'kokoro-en.wav': { lang: 'en', text: 'Good morning, how are you? The meeting starts at ten.' },
  'kokoro-hi.wav': { lang: 'hi', text: 'नमस्ते, आप कैसे हैं? बैठक दस बजे शुरू होगी।' },
  'mms-hi.wav': { lang: 'hi', text: 'नमस्ते, आप कैसे हैं? बैठक दस बजे शुरू होगी।' },
  'gtts-en.wav': { lang: 'en', text: 'Good morning, how are you? The meeting starts at ten.' },
  'gtts-hi.wav': { lang: 'hi', text: 'नमस्ते, आप कैसे हैं? बैठक दस बजे शुरू होगी।' },
  'gtts-te.wav': { lang: 'te', text: 'నమస్కారం, మీరు ఎలా ఉన్నారు? సమావేశం పది గంటలకు ప్రారంభమవుతుంది.' },
  'gtts-gu.wav': { lang: 'gu', text: 'નમસ્તે, તમે કેમ છો? મીટિંગ દસ વાગ્યે શરૂ થશે.' },
};

const t0 = Date.now();
console.log('Loading Whisper-tiny (onnx-community, dtype q4)...');
const asr = await pipeline('automatic-speech-recognition', 'onnx-community/whisper-tiny', { dtype: 'q4' });
console.log(`Whisper-tiny loaded in ${((Date.now() - t0) / 1000).toFixed(1)}s`);

const files = fs.readdirSync('./results/audio').filter(f => f.endsWith('.wav')).sort();
const results = [];
for (const f of files) {
  const exp = EXPECTED[f];
  if (!exp) { console.log(`skip ${f} (no expected transcript)`); continue; }
  const audio = readWav16k('./results/audio/' + f);
  const dur = audio.length / 16000;
  const s = Date.now();
  const out = await asr(audio, { language: exp.lang === 'en' ? 'english' : exp.lang === 'hi' ? 'hindi' : exp.lang === 'te' ? 'telugu' : 'gujarati', task: 'transcribe' });
  const ms = Date.now() - s;
  const row = { file: f, lang: exp.lang, audioSeconds: +dur.toFixed(2), ms, rtf: +(ms / 1000 / dur).toFixed(3), transcript: out.text.trim(), expected: exp.text };
  results.push(row);
  console.log(`[${f}] ${ms}ms for ${dur.toFixed(2)}s audio (RTF ${row.rtf})`);
  console.log(`  GOT: ${row.transcript}`);
  console.log(`  EXP: ${exp.text}`);
}
fs.writeFileSync('./results/stt.json', JSON.stringify(results, null, 2));
console.log('Wrote ./results/stt.json');
process.exit(0);
