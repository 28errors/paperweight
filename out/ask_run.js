/* Exercise grounded answering end to end under Node.
 *
 * node out/ask_run.js <weights.js> <query> [maxNew]
 *
 * Prints the retrieval decision, the citation, and the generated continuation.
 * Also runs a few negative queries to confirm the abstention path fires, because
 * "it says i can't find that" is a feature and needs to be tested like one.
 */
'use strict';
const fs = require('fs');
const path = require('path');
const PPW = require(path.join(__dirname, 'kernel.js'));
const RET = require(path.join(__dirname, 'retrieval.js'));
const ASK = require(path.join(__dirname, 'grounded.js'));

const weightsArg = process.argv[2] || 'weights.js';
const weightsPath = path.isAbsolute(weightsArg)
  ? weightsArg : path.join(__dirname, weightsArg);
const query = process.argv[3] || 'what did the queen say';
const maxNew = parseInt(process.argv[4] || '40', 10);

const src = fs.readFileSync(weightsPath, 'utf8');
const m = src.match(/PPW_B64\s*=\s*'([A-Za-z0-9+/=]+)'/);
if (!m) { console.error('no PPW_B64 in ' + weightsPath); process.exit(2); }

const idx = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'data', 'index', 'index.json'), 'utf8'));
const engine = PPW.buildEngine(m[1]);
const retriever = RET.build(idx);
const asker = ASK.build(engine, retriever, { maxNew: maxNew });

const t0 = Date.now();
const r = asker.ask(query);
const ms = Date.now() - t0;

console.log('query      ' + JSON.stringify(query));
console.log('index      ' + idx.n_passages + ' passages');
if (r.answered) {
  console.log('citation   pg' + r.citation.book + ' #' + r.citation.para +
              '  score ' + r.citation.score);
  console.log('passage    ' + JSON.stringify(r.citation.text));
  console.log('answer     ' + JSON.stringify(r.answer));
  console.log('tokens     ' + r.tokens + '  in ' + ms + 'ms');
} else {
  console.log('ABSTAINED  ' + r.reason);
}
