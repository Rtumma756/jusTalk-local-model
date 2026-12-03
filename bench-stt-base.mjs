// Comparison: Whisper-BASE (q4) vs tiny, same fixtures. Bigger model, better
// Indian-language transcription? Measures load + per-file latency + transcript.
import { pipeline, env } from '@huggingface/transformers';
import fs from 'node:fs';

env.cacheDir = './.cache';
env.allowLocalModels = true;

function readWav16k(path) {
  const buf = fs.readFileSync(path);
  let off = 12, dataOff = -1, dataLen = 0, sampleRate = 0, channels = 1;
  while (off + 8 <= buf.length) {
    const id = buf.toString('ascii', off, off + 4);
    const size = buf.readUInt32LE(off + 4);
    if (id === 'fmt ') { sampleRate = buf.readUInt32LE(off + 12); channels = buf.readUInt16LE(off + 10); }
    if (id === 'data') { dataOff = off + 8; dataLen = size; break; }
    off += 8 + size + (size % 2);
  }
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
  'gtts-en.wav': { lang: 'english', text: 'Good morning, how are you? The meeting starts at ten.' },
  'gtts-hi.wav': { lang: 'hindi', text: 'नमस्ते, आप कैसे हैं? बैठक दस बजे शुरू होगी।' },
  'gtts-te.wav': { lang: 'telugu', text: 'నమస్కారం, మీరు ఎలా ఉన్నారు? సమావేశం పది గంటలకు ప్రారంభమవుతుంది.' },
  'gtts-gu.wav': { lang: 'gujarati', text: 'નમસ્તે, તમે કેમ છો? મીટિંગ દસ વાગ્યે શરૂ થશે.' },
};

const t0 = Date.now();
console.log('Loading Whisper-base (onnx-community, dtype q4)...');
const asr = await pipeline('automatic-speech-recognition', 'onnx-community/whisper-base', { dtype: 'q4' });
console.log(`Whisper-base loaded in ${((Date.now() - t0) / 1000).toFixed(1)}s`);

const results = [];
for (const f of Object.keys(EXPECTED).sort()) {
  const audio = readWav16k('./results/audio/' + f);
  const dur = audio.length / 16000;
  const s = Date.now();
  const out = await asr(audio, { language: EXPECTED[f].lang, task: 'transcribe' });
  const ms = Date.now() - s;
  const row = { file: f, audioSeconds: +dur.toFixed(2), ms, rtf: +(ms / 1000 / dur).toFixed(3), transcript: out.text.trim(), expected: EXPECTED[f].text };
  results.push(row);
  console.log(`[${f}] ${ms}ms RTF ${row.rtf}\n  GOT: ${row.transcript}\n  EXP: ${EXPECTED[f].text}`);
}
fs.writeFileSync('./results/stt-base.json', JSON.stringify(results, null, 2));
console.log('Wrote ./results/stt-base.json');
process.exit(0);
