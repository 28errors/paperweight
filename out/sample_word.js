/* Sample completions from a word-level checkpoint.

Word-level, so the decoder needs the tokeniser as well as the weights.
Called as: node out/sample_word.js <weights.js> "<prompt>" <n_tokens> [temps...]
 */
'use strict';
const fs = require('fs');
const path = require('path');
const PPW = require(path.join(__dirname, 'kernel.js'));
const TOK = require(path.join(__dirname, 'tokenizer.js'));

const weightsPath = path.isAbsolute(process.argv[2])
  ? process.argv[2] : path.join(__dirname, process.argv[2]);
const prompt = process.argv[3] || 'alice was';
const nNew = parseInt(process.argv[4] || '40', 10);

const src = fs.readFileSync(weightsPath, 'utf8');
const m = src.match(/PPW_B64\s*=\s*'([A-Za-z0-9+/=]+)'/);
if (!m) { console.error('no PPW_B64 in ' + weightsPath); process.exit(2); }

const eng = PPW.buildEngine(m[1]);
const temps = process.argv.slice(5).map(Number);
const list = temps.length ? temps : [0.7, 0.9];

// The engine carries the vocabulary; rebuild the tokeniser around it.
const tok = TOK.build(eng.vocab, eng.isWord);

for (const t of list) {
  const ids = tok.encode(prompt);
  let cur = ids.slice();
  const out = [];
  for (let i = 0; i < nNew; i++) {
    const next = eng.nextToken(cur, t, t > 0 ? 8 : 0);
    if (next === null || next === undefined) break;
    cur.push(next);
    if (cur.length > eng.cfg.ctx) cur = cur.slice(cur.length - eng.cfg.ctx);
    if (eng.vocab[next] && eng.vocab[next].charAt(0) === '<') break;
    out.push(next);
  }
  // prompt tokens are already part of cur, and decode handles the join rule, so
  // decoding the whole thing at once is enough.
  const full = ids.concat(out);
  console.log(`T=${t.toFixed(1)}  ${JSON.stringify(tok.decode(full))}`);
}
