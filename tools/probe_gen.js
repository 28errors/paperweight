/* Sample continuations from an exported weights file, using the same ES5 kernel the PDF runs.
 *
 * Exists so a training run can be judged by what it writes rather than by a loss number alone.
 * Loss tells you it is improving; this tells you whether it is improving in a way a reader would
 * notice.
 *
 *   node tools/probe_gen.js out/weights_probe.js [n_passages] [max_new]
 */
'use strict';
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const weightsFile = process.argv[2] || 'out/weights.js';
const nPassages = parseInt(process.argv[3] || '6', 10);
const maxNew = parseInt(process.argv[4] || '40', 10);

const src = fs.readFileSync(path.join(ROOT, 'out', 'kernel.js'), 'utf8') + '\n' +
            fs.readFileSync(path.join(ROOT, weightsFile), 'utf8') + '\n' +
            ';return { PPW: PPW, PPW_B64: PPW_B64 };';
const api = new Function('var window = undefined;\n' + src)();
const engine = api.PPW.buildEngine(api.PPW_B64);

const idx = JSON.parse(fs.readFileSync(path.join(ROOT, 'out', 'index.json'), 'utf8'));
const pages = {};
for (const k of Object.keys(idx)) if (k !== 'passages') pages[k] = idx[k];

// A spread: definitional prose, a status code, a method, a header, and something structural.
const wanted = ['sec 8.3', 'sec 15.5.5', 'sec 9.2.2', 'sec 12.5.5', 'sec 3.1', 'sec 14.2'];
const chosen = [];
for (const book of wanted) {
  const p = idx.passages.find(function (x) { return x.book === book; });
  if (p) chosen.push(p);
}
for (const p of idx.passages) {
  if (chosen.length >= nPassages) break;
  if (chosen.indexOf(p) === -1) chosen.push(p);
}

const opts = { repetitionPenalty: 1.2, penaltyWindow: 128, noRepeatNgram: 3, topP: 0.9 };

console.log('weights: ' + weightsFile);
console.log('config : ' + engine.cfg.nLayer + ' layers, ' + engine.cfg.dModel + ' wide, ' +
            engine.cfg.nHead + ' heads, vocab ' + engine.cfg.vocabSize);
console.log('decode : temp 0.5, top-k 20, repetition penalty 1.2\n');

let ms = 0, n = 0;
for (const p of chosen.slice(0, nPassages)) {
  const t0 = Date.now();
  const r = engine.generate(p.text, maxNew, 0.5, 20, opts);
  const dt = Date.now() - t0;
  ms += dt; n += 1;
  const out = String(r.text || '').split(String.fromCharCode(10)).join(' ')
    .replace(/\s{2,}/g, ' ').replace(/^\s+|\s+$/g, '');
  console.log('--- ' + p.book + '  ' + (p.title || ''));
  console.log('  ' + (out || '(nothing)'));
  console.log('  [' + dt + ' ms]\n');
}
console.log('average ' + Math.round(ms / Math.max(n, 1)) + ' ms per ' + maxNew + ' tokens');
