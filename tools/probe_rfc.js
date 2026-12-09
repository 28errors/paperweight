/* Probe retrieval over the shipped index for a handful of RFC questions.
 *
 * No model, no generation: this only answers "does BM25 find the right section, and with what
 * score". That score distribution is what the gate threshold has to be set from, and guessing
 * it is how a document ends up either refusing everything or citing nonsense.
 *
 * Usage: node tools/probe_rfc.js [index.json]
 */
'use strict';

const fs = require('fs');
const path = require('path');

const IDX = process.argv[2] || 'out/index.json';

function libs() {
  return ['out/retrieval.js', IDX === 'out/index.json' ? 'web/retrieval_index.js' : IDX]
    .map((f) => {
      const src = fs.readFileSync(path.join(__dirname, '..', f), 'utf8');
      return src;
    })
    .join('\n');
}

const api = new Function(
  'var window = undefined;\n' + libs() + '\n;return { PPW_RET: PPW_RET, PPW_IDX: PPW_IDX };'
)();
const RET = api.PPW_RET.build(api.PPW_IDX);

const CASES = [
  ['what does Content-Type indicate', ['8.3']],
  ['which status code means not found', ['15.5.5']],
  ['when should a 500 be returned', ['15.6.1']],
  ['what is a representation', ['3.2']],
  ['how does caching work', ['9.2.3', '13']],
  ['what is the difference between PUT and POST', ['9.3.4', '9.3.3', '9.3.2']],
  ['how long should a client wait before retrying', ['10.2.3']],
  ['what is an idempotent method', ['9.2.2']],
  ['what does the Retry-After header mean', ['10.2.3']],
  ['which methods are safe', ['9.2.1']],
  ['how should a server handle a malformed request', ['15.5.1']],
  ['what is content negotiation', ['12', '12.1', '12.3']],
  ['what does 401 unauthorized mean', ['15.5.2']],
  ['how are field values defined', ['5.5']],
  ['what is a user agent', ['10.1.5', '2.2']],
  ['how does a proxy differ from a gateway', ['3.7']],
  ['what is the purpose of the Host header', ['7.2']],
  ['what does 206 partial content return', ['15.3.7']],
  ['when is 304 not modified used', ['15.4.5']],
  ['what is a trailer field', ['6.5', '6.5.1']],
];

let best = [];
console.log(`${'question'.padEnd(52)} ${'top section'.padEnd(12)} ${'score'.padStart(6)}  hit`);
console.log('-'.repeat(88));
let hits1 = 0;
for (const [q, want] of CASES) {
  const hits = RET.search(q, 3);
  const top = hits[0];
  const sec = top ? top.passage.book.replace('sec ', '') : '(none)';
  const score = top ? top.score.toFixed(2) : '0';
  const hit = top && want.some((w) => sec === w || sec.startsWith(w + '.')) ? 'Y' : '';
  if (hit) hits1++;
  if (hit) best.push(top.score);
  console.log(`${q.slice(0, 51).padEnd(52)} ${sec.padEnd(12)} ${String(score).padStart(6)}  ${hit}`);
}
console.log('');
console.log(`top-1 accuracy: ${hits1}/${CASES.length}`);

const scores = CASES.map(([q]) => (RET.search(q, 1)[0] || {}).score || 0).sort((a, b) => a - b);
const q = (p) => scores[Math.floor(p * (scores.length - 1))];
console.log('');
console.log(`top-1 score spread: min ${scores[0].toFixed(2)}  p10 ${q(0.1).toFixed(2)}` +
            `  median ${q(0.5).toFixed(2)}  max ${scores[scores.length - 1].toFixed(2)}`);

// A deliberately unanswerable question, to see what "nothing in here" scores like.
for (const off of ['how do i bake sourdough bread', 'what is the population of peru',
                   'explain quantum entanglement']) {
  const h = RET.search(off, 1)[0];
  console.log(`off-topic ${JSON.stringify(off).padEnd(34)} -> ${h ? h.score.toFixed(2) : '0'}`);
}
