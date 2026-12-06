/* Pick a sampling temperature for the TinyStories model by reading the output.
 *
 * The shipped default of 0.5 was chosen on three queries against the Gutenberg model,
 * which had a different vocabulary and a different failure mode. Carrying that constant
 * over unmeasured is how you get looping text and blame the model: the TinyStories run
 * already showed that greedy decoding alone produces "she was so excited to see the".
 *
 * So this prints the same prompt at several temperatures and leaves the judgement visible
 * rather than collapsing it to a number. Repetition is detected mechanically too: the
 * longest repeated 3-gram is reported, because a loop is the specific defect being fixed.
 */
'use strict';
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const src = [
  path.join(ROOT, 'out', 'kernel.js'),
  path.join(ROOT, 'pdf', 'weights.js'),
].map(function (p) { return fs.readFileSync(p, 'utf8'); }).join('\n');

const PPWLIB = (new Function(src + '\n; return PPW;'))();
const ENGINE_SRC = fs.readFileSync(path.join(ROOT, 'pdf', 'weights.js'), 'utf8');
const B64 = /var PPW_B64 = '([^']+)'/.exec(ENGINE_SRC)[1];
const PPW = PPWLIB.buildEngine(B64);

function longestLoop(text) {
  const w = text.split(/\s+/).filter(Boolean);
  let best = 0;
  for (let n = 3; n <= 12; n++) {
    for (let i = 0; i + 2 * n <= w.length; i++) {
      const a = w.slice(i, i + n).join(' ');
      const b = w.slice(i + n, i + 2 * n).join(' ');
      if (a === b) best = Math.max(best, n);
    }
  }
  return best;
}

const prompts = [
  'once upon a time there was a little',
  'the dog was very',
  'lily wanted to',
];

const temps = [0.5, 0.7, 0.8, 0.9, 1.0];

console.log('params', PPW.weights_loaded, 'tensors  vocab', PPW.cfg.vocab_size,
            ' ctx', PPW.cfg.ctx);

const summary = {};
for (const t of temps) {
  let loops = 0;
  let unk = 0;
  console.log('\n=== temperature ' + t);
  for (const p of prompts) {
    const r = PPW.generate(p, 90, t, 8);
    const text = r.text.trim();
    const lp = longestLoop(text);
    loops += lp;
    unk += (text.match(/\u2588|\?/g) || []).length;
    console.log('  ' + p);
    console.log('    ' + text.slice(0, 260));
    console.log('    loop=' + lp + ' words  tokens=' + r.tokens);
  }
  summary[t] = { loop: loops, unk: unk };
}

console.log('\n=== summary (lower loop is better, 0 is clean)');
for (const t of temps) {
  console.log('  T=' + t.toFixed(1) + '  repeated 3gram length total=' +
              summary[t].loop + '  unk-ish chars=' + summary[t].unk);
}
