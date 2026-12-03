// Benchmark: local on-device TTS — Kokoro-82M (en/hi) + MMS-TTS (hi)
// Writes WAV fixtures to ./results/audio/ for the STT bench.
import { pipeline, env } from '@huggingface/transformers';
import fs from 'node:fs';

env.cacheDir = './.cache';
env.allowLocalModels = true;

fs.mkdirSync('./results/audio', { recursive: true });

function writeWav(path, float32, sampleRate) {
  const n = float32.length;
  const buf = Buffer.alloc(44 + n * 2);
  buf.write('RIFF', 0); buf.writeUInt32LE(36 + n * 2, 4); buf.write('WAVE', 8);
  buf.write('fmt ', 12); buf.writeUInt32LE(16, 16); buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22); buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28); buf.writeUInt16LE(2, 32); buf.writeUInt16LE(16, 34);
  buf.write('data', 36); buf.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, float32[i]));
    buf.writeInt16LE(Math.round(s * 32767), 44 + i * 2);
  }
  fs.writeFileSync(path, buf);
}

const results = [];
async function synth(pipe, label, text, opts, outFile) {
  const s = Date.now();
  const out = await pipe(text, opts);
  const ms = Date.now() - s;
  const audio = out.audio ?? out;
  const sr = out.sampling_rate ?? 24000;
  const dur = audio.length / sr;
  writeWav(outFile, audio, sr);
  const row = { label, text, ms, audioSeconds: +dur.toFixed(2), rtf: +(ms / 1000 / dur).toFixed(3), file: outFile, samplingRate: sr };
  results.push(row);
  console.log(`[${label}] ${ms}ms for ${dur.toFixed(2)}s audio (RTF ${row.rtf}) -> ${outFile}`);
}

// --- Kokoro-82M (en + hi) ---
try {
  const t0 = Date.now();
  const kokoro = await pipeline('text-to-speech', 'onnx-community/Kokoro-82M', { dtype: 'q8' });
  console.log(`Kokoro-82M loaded in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  await synth(kokoro, 'kokoro-en', 'Good morning, how are you? The meeting starts at ten.', { speaker: 'af_heart' }, './results/audio/kokoro-en.wav');
  await synth(kokoro, 'kokoro-hi', 'नमस्ते, आप कैसे हैं? बैठक दस बजे शुरू होगी।', { speaker: 'hf_alpha' }, './results/audio/kokoro-hi.wav');
  kokoro.dispose?.();
} catch (e) {
  console.log('Kokoro FAILED:', String(e).slice(0, 300));
  results.push({ label: 'kokoro', error: String(e).slice(0, 300) });
}

// --- MMS-TTS Hindi (Xenova) ---
try {
  const t0 = Date.now();
  const mms = await pipeline('text-to-speech', 'Xenova/mms-tts-hin');
  console.log(`MMS-TTS-hin loaded in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  await synth(mms, 'mms-hin', 'नमस्ते, आप कैसे हैं? बैठक दस बजे शुरू होगी।', {}, './results/audio/mms-hi.wav');
  mms.dispose?.();
} catch (e) {
  console.log('MMS-TTS-hin FAILED:', String(e).slice(0, 300));
  results.push({ label: 'mms-hin', error: String(e).slice(0, 300) });
}

fs.writeFileSync('./results/tts.json', JSON.stringify(results, null, 2));
console.log('Wrote ./results/tts.json');
process.exit(0);
