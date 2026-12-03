// Script normalisation for the JusTalk local STT path.
// Whisper-small outputs Hindi correctly in Devanagari, but renders Gujarati
// and Telugu speech in Devanagari too (phonetically right, wrong script).
// Devanagari, Gujarati and Telugu are all Brahmi-derived with a near 1:1
// codepoint correspondence, so the conversion is a deterministic offset map
// plus a few special cases — no model, no network, no guessing.
// Works in Node and in the browser (plain ES module, no dependencies).
//
// Also: truncateRunaway() cuts the transcript at a runaway repetition
// (same character 4+ times in a row) — Whisper-small can loop on Telugu
// ("प्रारम्वोँँँँ…"), which both corrupts the text and explodes decode time.

const GUJR_OFFSET = 0x0a80 - 0x0900; // +0x180
const TELU_OFFSET = 0x0c00 - 0x0900; // +0x300

// Devanagari codepoints that map by plain offset, per target script.
const OFFSET_RANGES = [
  [0x0901, 0x0939], // signs + vowels + consonants (nukta handled separately)
  [0x093d, 0x094d], // avagraha, vowel signs, virama
  [0x0960, 0x096f], // long vowels, danda, digits
];

// Single-codepoint Devanagari letters with no nukta-free equivalent: map to
// the plain base consonant (the nukta is dropped, the sound stays close).
const NUKTA_BASE = {
  0x0958: 0x0915, // क़ -> क
  0x0959: 0x0916, // ख़ -> ख
  0x095a: 0x0917, // ग़ -> ग
  0x095b: 0x091c, // ज़ -> ज
  0x095c: 0x0921, // ड़ -> ड
  0x095d: 0x0922, // ढ़ -> ढ
  0x095e: 0x092b, // फ़ -> फ
  0x095f: 0x092f, // य़ -> य
};

// Short-a "ऄ" has no letter in Gujarati/Telugu; use plain अ.
const SPECIAL_BASE = { 0x0904: 0x0905 };

function convertChar(cp, offset, target) {
  if (cp === 0x093c) return ''; // nukta combining mark: drop
  if (cp === 0x0950) return target === 'gujr' ? 'ૐ' : 'ఓం'; // ॐ
  if (cp === 0x0970) return target === 'gujr' ? '૰' : ''; // abbreviation sign
  if (NUKTA_BASE[cp]) cp = NUKTA_BASE[cp];
  if (SPECIAL_BASE[cp]) cp = SPECIAL_BASE[cp];
  for (const [lo, hi] of OFFSET_RANGES) {
    if (cp >= lo && cp <= hi) return String.fromCodePoint(cp + offset);
  }
  return null; // not Devanagari / not convertible: leave as-is
}

export function devanagariTo(text, target) {
  const offset = target === 'gujr' ? GUJR_OFFSET : TELU_OFFSET;
  let out = '';
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    if (cp >= 0x0900 && cp <= 0x097f) {
      const mapped = convertChar(cp, offset, target);
      out += mapped === null ? ch : mapped;
    } else {
      out += ch;
    }
  }
  return out;
}

const SCRIPT_RANGES = {
  deva: [0x0900, 0x097f],
  gujr: [0x0a80, 0x0aff],
  telu: [0x0c00, 0x0c7f],
  taml: [0x0b80, 0x0bff],
  arab: [0x0600, 0x06ff],
  latn: [0x0041, 0x007a],
};

export function scriptShares(text) {
  const letters = [...text].filter(c => /\p{L}/u.test(c));
  const total = letters.length || 1;
  const counts = {};
  for (const c of letters) {
    const cp = c.codePointAt(0);
    let s = 'other';
    for (const [name, [lo, hi]] of Object.entries(SCRIPT_RANGES)) {
      if (cp >= lo && cp <= hi) { s = name; break; }
    }
    counts[s] = (counts[s] || 0) + 1;
  }
  const out = {};
  for (const [s, n] of Object.entries(counts)) out[s] = +(100 * n / total).toFixed(1);
  return out;
}

// Dominant Indic script of a transcript (devanagari/gujarati/telugu/...),
// or 'latn' if it is romanized, or null if there are no letters.
export function dominantScript(text) {
  const shares = scriptShares(text);
  let best = null, bestPct = 0;
  for (const [s, p] of Object.entries(shares)) {
    if (p > bestPct) { best = s; bestPct = p; }
  }
  return bestPct >= 50 ? best : null;
}

// Cut a transcript at the first run of the same character 4+ times.
// Whisper-small's Telugu loop emits "ोंोंों…" for hundreds of tokens; the
// clean prefix before the run is kept, the loop is discarded.
export function truncateRunaway(text, minRun = 4) {
  let run = 1;
  const chars = [...text];
  for (let i = 1; i < chars.length; i++) {
    if (chars[i] === chars[i - 1]) {
      run++;
      if (run >= minRun) return chars.slice(0, i - minRun + 1).join('').trimEnd();
    } else {
      run = 1;
    }
  }
  return text;
}

// Full fix for one transcript: if the source language is Gujarati or Telugu
// but the transcript came out in Devanagari, convert it to the native script.
// Hindi and English pass through unchanged.
export function normalizeTranscript(text, lang) {
  const clean = truncateRunaway(text);
  if (lang === 'gu' && dominantScript(clean) === 'deva') return devanagariTo(clean, 'gujr');
  if (lang === 'te' && dominantScript(clean) === 'deva') return devanagariTo(clean, 'telu');
  return clean;
}
