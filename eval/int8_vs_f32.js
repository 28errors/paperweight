/* Does quantising to int8 actually change the output? The parity script proves the ES5
 * kernel matches PyTorch in float32. It says nothing about whether shipping the int8
 * weights instead costs anything a reader would notice, which is the question that decides
 * whether a 4x smaller file was a free win or a quiet downgrade.
 *
 * Method: run the same prompts through the f32 export and the int8 export at the settings
 * the page uses, and compare the generated text token by token. Reports exact-match rate
 * and the first position where they diverge, because "same first 6 words then a different
 * word" and "different immediately" are very different results.
 */
'use strict';
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const kernel = fs.readFileSync(path.join(ROOT, 'out', 'kernel.js'), 'utf8');
const tok = fs.readFileSync(path.join(ROOT, 'out', 'tokenizer.js'), 'utf8');

function load(weightsFile) {
  const w = fs.readFileSync(path.join(ROOT, weightsFile), 'utf8');
  const b64 = /var PPW_B64 = '([^']+)'/.exec(w)[1];
  const PPW = (new Function(kernel + '\n' + tok + '\n; return PPW;'))();
  return PPW.buildEngine(b64);
}

const int8 = load('pdf/weights.js');
const f32 = load('out/weights_f32_tiny.js');

const PROMPTS = [
  'once upon a time there was a little',
  'the dog was very',
  'lily wanted to',
  'she opened the box and found',
  'one day tom found a',
  'the little bird was',
  'his mum said',
  'they played in the park',
];

const TEMPS = [0, 0.9];   // 0 = greedy/deterministic, 0.9 = what the page uses
const N = 40;

console.log('int8 vs float32, same prompts, same seed\n');
console.log('T     exact   mean-divergence-position');
console.log('-'.repeat(46));

const out = [];
for (const T of TEMPS) {
  let exact = 0;
  let sumDiv = 0;
  let divCount = 0;

  for (const p of PROMPTS) {
    const a = int8.generate(p, N, T, 8).text.trim();
    const b = f32.generate(p, N, T, 8).text.trim();
    const aw = a.split(/\s+/);
    const bw = b.split(/\s+/);
    if (a === b) { exact++; continue; }
    let d = 0;
    while (d < aw.length && d < bw.length && aw[d] === bw[d]) d++;
    sumDiv += d;
    divCount++;
  }

  const pct = (exact / PROMPTS.length * 100).toFixed(0);
  const meanDiv = divCount ? (sumDiv / divCount).toFixed(1) : 'n/a';
  console.log(`${T.toFixed(1)}   ${exact}/${PROMPTS.length} (${pct}%)   ${meanDiv} words`);
  out.push({ temperature: T, exact: exact, prompts: PROMPTS.length,
             mean_divergence_word: divCount ? +(sumDiv / divCount).toFixed(2) : null });
}

/* Sizes, read from the files rather than remembered. */
const sizeOf = f => fs.statSync(path.join(ROOT, f)).size;
const meta = /var PPW_META = (\{.*?\});/.exec(
  fs.readFileSync(path.join(ROOT, 'pdf', 'weights.js'), 'utf8'))[1];

console.log('\nfile sizes');
console.log('  int8 blob      ', JSON.parse(meta).blob_bytes, 'bytes');
console.log('  f32 blob       ', (JSON.parse(meta).blob_bytes * 4), 'bytes (4 bytes per weight)');
console.log('  kernel         ', sizeOf('out/kernel.js'), 'bytes');
console.log('  shipped pdf    ', sizeOf('pdf/paperweight.pdf'), 'bytes');

fs.writeFileSync(path.join(ROOT, 'eval', 'int8_vs_f32.json'),
  JSON.stringify({ n_tokens: N, results: out }, null, 1));
console.log('\nwrote eval/int8_vs_f32.json');
