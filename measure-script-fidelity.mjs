// Measure script fidelity of Whisper transcripts vs expected native script.
// Usage: node measure-script-fidelity.mjs [results/stt.json ...]
// For each transcript, reports the share of letters in: the expected native
// script, Latin (romanized), other scripts, plus a word-level exact-ish score.
import fs from 'node:fs';

const RANGES = {
  deva: [0x0900, 0x097f], // Devanagari (Hindi)
  telu: [0x0c00, 0x0c7f], // Telugu
  gujr: [0x0a80, 0x0aff], // Gujarati
  taml: [0x0b80, 0x0bff], // Tamil
  arab: [0x0600, 0x06ff], // Arabic/Urdu
  latn: [0x0041, 0x007a], // Basic Latin letters (A-Z a-z)
};

const LANG_SCRIPT = { hi: 'deva', te: 'telu', gu: 'gujr', en: 'latn' };

function scriptOf(ch) {
  const cp = ch.codePointAt(0);
  for (const [name, [lo, hi]] of Object.entries(RANGES)) {
    if (cp >= lo && cp <= hi) return name;
  }
  return null; // digit, punctuation, space, combining mark outside ranges, etc.
}

function analyse(text, lang) {
  const letters = [...text].filter(c => /\p{L}/u.test(c));
  const total = letters.length || 1;
  const counts = {};
  for (const c of letters) {
    const s = scriptOf(c) || 'other';
    counts[s] = (counts[s] || 0) + 1;
  }
  const want = LANG_SCRIPT[lang];
  const pct = s => +(100 * (counts[s] || 0) / total).toFixed(1);
  const present = Object.entries(counts).filter(([, n]) => n / total >= 0.05).map(([s]) => s);
  return {
    letters: letters.length,
    nativePct: lang === 'en' ? pct('latn') : pct(want),
    latinPct: pct('latn'),
    otherScripts: Object.fromEntries(Object.entries(counts).filter(([s]) => s !== 'latn' && s !== want && (counts[s] / total) >= 0.01).map(([s, n]) => [s, +(100 * n / total).toFixed(1)])),
    mixed: present.length > 1,
    scriptsPresent: present,
  };
}

function norm(s) {
  return s.toLowerCase().replace(/[.,!?।?؟\s]+/g, ' ').trim();
}

const files = process.argv.slice(2);
if (!files.length) { console.error('usage: node measure-script-fidelity.mjs results/stt.json ...'); process.exit(1); }

for (const f of files) {
  const rows = JSON.parse(fs.readFileSync(f, 'utf8'));
  console.log(`\n=== ${f} ===`);
  let agg = { native: 0, latin: 0, n: 0 };
  for (const r of rows) {
    const lang = r.lang || ({ 'gtts-hi': 'hi', 'gtts-te': 'te', 'gtts-gu': 'gu', 'gtts-en': 'en', 'mms-hi': 'hi', 'kokoro-hi': 'hi', 'kokoro-en': 'en' })[r.file.replace('.wav', '')] || 'en';
    const a = analyse(r.transcript, lang);
    const expWords = norm(r.expected).split(' ').filter(Boolean);
    const gotWords = norm(r.transcript).split(' ').filter(Boolean);
    const exact = expWords.filter(w => gotWords.includes(w)).length;
    const wordRecall = expWords.length ? +(100 * exact / expWords.length).toFixed(1) : 0;
    console.log(`[${r.file}] lang=${lang} letters=${a.letters} native=${a.nativePct}% latin=${a.latinPct}% other=${JSON.stringify(a.otherScripts)} mixed=${a.mixed} wordRecall=${wordRecall}% rtf=${r.rtf}`);
    console.log(`  GOT: ${r.transcript}`);
    if (lang !== 'en') { agg.native += a.nativePct; agg.latin += a.latinPct; agg.n++; }
  }
  if (agg.n) console.log(`MEAN non-en: native=${(agg.native / agg.n).toFixed(1)}% latin=${(agg.latin / agg.n).toFixed(1)}% (n=${agg.n})`);
}
