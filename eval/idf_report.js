/* Print the IDF of every query term against the index, for good and bad queries.
 * Guessing a threshold twice already failed; this measures it.
 */
'use strict';
const fs = require('fs');
const path = require('path');
const RET = require(path.join(__dirname, '..', 'out', 'retrieval.js'));

const idx = JSON.parse(fs.readFileSync(
  path.join(__dirname, '..', 'data', 'index', 'index.json'), 'utf8'));
const r = RET.build(idx);

const GOOD = [
  'the queen shouted off with her head',
  'alice fell down the rabbit hole',
  'what did the hatter say about time',
  'the pigeon and the serpent',
  'a white rabbit with pink eyes',
];
const BAD = [
  'what is the capital of france',
  'how do i file a tax return',
  'explain quantum entanglement',
  'who won the 2018 world cup',
];

function analyse(label, queries) {
  console.log('=== ' + label);
  for (const q of queries) {
    const hits = r.search(q, 1);
    if (!hits.length) { console.log('  ' + JSON.stringify(q) + ' -> no hits'); continue; }
    const top = hits[0];
    const terms = r.scan(q.toLowerCase());
    const parts = [];
    for (const t of terms) {
      if (t.length < 3) continue;
      const idf = r.idfOf(t);
      const inPass = top.passage.text.toLowerCase().indexOf(t) !== -1;
      parts.push(t + ':' + idf.toFixed(2) + (inPass ? '*' : ''));
    }
    console.log('  ' + JSON.stringify(q).slice(0, 42).padEnd(44) +
                ' score ' + top.score.toFixed(2).padStart(6) +
                '  ' + parts.join(' '));
  }
  console.log('  (* = term appears in the winning passage)');
}

analyse('SHOULD ANSWER', GOOD);
console.log();
analyse('SHOULD REFUSE', BAD);
