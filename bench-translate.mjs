// Benchmark: local text translation with NLLB-200-distilled-600M (transformers.js, CPU, q8)
// JusTalk languages: English, Telugu, Hindi, Gujarati. No cloud, no API key.
import { pipeline, env } from '@huggingface/transformers';
import fs from 'node:fs';

env.cacheDir = './.cache';
env.allowLocalModels = true;

const MODEL = process.env.LOCAL_MODEL || 'Xenova/nllb-200-distilled-600M';
// LOCAL_MODEL can be a local dir (e.g. the packaged q8 output) —
// env.allowLocalModels is on, so pipeline() loads it from disk.

const SENTENCES = {
  en: [
    'Good morning, how are you? The meeting starts at ten o\'clock.',
    'Please send me the report by tomorrow evening, and let me know if anything is missing.',
  ],
  hi: [
    'नमस्ते, आप कैसे हैं? बैठक दस बजे शुरू होगी।',
    'कृपया मुझे कल शाम तक रिपोर्ट भेज दीजिए।',
  ],
  te: [
    'నమస్కారం, మీరు ఎలా ఉన్నారు? సమావేశం పది గంటలకు ప్రారంభమవుతుంది.',
    'దయచేసి నాకు రేపు సాయంత్రం లోపు నివేదిక పంపండి.',
  ],
  gu: [
    'નમસ્તે, તમે કેમ છો? મીટિંગ દસ વાગ્યે શરૂ થશે.',
    'કૃપા કરીને મને આવતીકાલે સાંજ સુધીમાં રિપોર્ટ મોકલો.',
  ],
};

const PAIRS = [
  ['en', 'te'], ['en', 'hi'], ['en', 'gu'],
  ['te', 'en'], ['hi', 'en'], ['gu', 'en'],
  ['hi', 'te'], ['te', 'hi'],
];
// code-mixed English/Hindi as spoken in real calls
const CODE_MIXED = [
  { from: 'en', to: 'hi', text: 'Meeting kal hai, please join on time.' },
  { from: 'en', to: 'te', text: 'Meeting kal hai, please join on time.' },
];

const t0 = Date.now();
console.log(`Loading NLLB-200-distilled-600M (dtype q8) from ${MODEL}...`);
const translator = await pipeline('translation', MODEL, { dtype: 'q8' });
const loadMs = Date.now() - t0;
console.log(`Model loaded in ${(loadMs / 1000).toFixed(1)}s`);

// warm-up (excludes first-run graph init from timings)
await translator('Hello, how are you?', { src_lang: LANG.en, tgt_lang: LANG.hi });
console.log('Warm-up done.\n');

const results = [];
async function runOne(from, to, text) {
  const s = Date.now();
  const out = await translator(text, { src_lang: LANG[from], tgt_lang: LANG[to] });
  const ms = Date.now() - s;
  const row = { from, to, ms, input: text, output: out[0].translation_text };
  results.push(row);
  console.log(`[${from}->${to}] ${ms}ms`);
  console.log(`  IN : ${text}`);
  console.log(`  OUT: ${row.output}`);
}

for (const [from, to] of PAIRS) {
  for (const text of SENTENCES[from]) await runOne(from, to, text);
}
for (const cm of CODE_MIXED) await runOne(cm.from, cm.to, cm.text);

const lats = results.map(r => r.ms).sort((a, b) => a - b);
const summary = {
  model: MODEL,
  dtype: 'q8',
  loadMs,
  translations: results.length,
  latencyMs: {
    min: lats[0],
    median: lats[Math.floor(lats.length / 2)],
    p95: lats[Math.floor(lats.length * 0.95)],
    max: lats[lats.length - 1],
    mean: Math.round(lats.reduce((a, b) => a + b, 0) / lats.length),
  },
  results,
};
fs.mkdirSync('./results', { recursive: true });
const outPath = process.env.LOCAL_MODEL ? './results/translate-packaged.json' : './results/translate.json';
fs.writeFileSync(outPath, JSON.stringify(summary, null, 2));
console.log('\nSUMMARY:', JSON.stringify(summary.latencyMs), `load=${(loadMs / 1000).toFixed(1)}s`);
console.log(`Wrote ${outPath}`);
process.exit(0);
