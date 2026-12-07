/* Produce real example answers from the shipped weights and index.
 *
 * Every query below is actually run: the citation, the bm25 score, the page number and the
 * generated continuation are copied out of the result, never written by hand. If a query is
 * refused, that is recorded as a refusal so the page can show what a refusal looks like.
 *
 * Usage: node tools/examples.js out/examples.json
 */
'use strict';

const fs = require('fs');
const path = require('path');

const OUT = process.argv[2] || 'out/examples.json';
const MAX_NEW = 42;

const QUERIES = [
  'little girl named lily',
  'the dog wanted to play',
  'once upon a time there was a little',
  'a boy found a magic box',
  'the cat sat on the mat',
  'she was very sad and lonely',
  'he went to the park with his friend',
  'the dragon was very big',
  'mom said it was time for bed',
  'they played in the snow all day',
  'the little bird could not fly',
  'tom was scared of the dark',
  'i want to eat pizza',
  'alice was',
  'quantum chromodynamics',
];

function libs() {
  return [
    'out/kernel.js',
    'out/retrieval.js',
    'web/retrieval_index.js',   // the index lives with the web copy, not in out/
    'out/grounded.js',
    'out/weights.js',
  ].map((f) => fs.readFileSync(path.join(__dirname, '..', f), 'utf8')).join('\n');
}

// Each file declares its API with `var`, which inside a Function body stays local, so hand
// the globals back rather than hoping they leak.
const api = new Function(
  'var window = undefined;\n' + libs() +
  '\n;return { PPW: PPW, PPW_RET: PPW_RET, PPW_ASK: PPW_ASK,' +
  '  PPW_IDX: PPW_IDX, PPW_B64: PPW_B64 };'
)();

const ENGINE = api.PPW.buildEngine(api.PPW_B64);
const RET = api.PPW_RET.build(api.PPW_IDX);
const ASK = api.PPW_ASK.build(ENGINE, RET, { maxNew: MAX_NEW });

let pageMap = {};
try {
  pageMap = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'web', 'page_map.json'), 'utf8'));
} catch (e) {
  console.error('no page map, page numbers will be null');
}

const rows = [];
for (const q of QUERIES) {
  const t0 = Date.now();
  const r = ASK.ask(q);
  const ms = Date.now() - t0;
  const row = {
    query: q,
    answered: !!r.answered,
    ms,
    tokens: r.tokens || 0,
    candidates: r.candidates || 0,
  };
  if (r.answered) {
    row.book = r.citation.book;
    row.para = r.citation.para;
    row.page = pageMap[r.citation.book] || null;
    row.score = typeof r.citation.score === 'number'
      ? Math.round(r.citation.score * 100) / 100
      : r.citation.score;
    row.passage = r.citation.text;
    row.answer = r.answer;
  } else {
    row.reason = r.reason;
  }
  rows.push(row);
  console.log(
    `${row.answered ? 'CITED' : 'REFUSED'}  ${JSON.stringify(q).padEnd(46)} ` +
    (row.answered
      ? `${row.book} #${row.para} p${row.page} bm25 ${row.score} tokens=${row.tokens}`
      : `${row.candidates} candidates, 0 matched`)
  );
}

fs.writeFileSync(OUT, JSON.stringify(rows, null, 2) + '\n', 'utf8');
const ok = rows.filter((r) => r.answered).length;
console.log(`\n${ok}/${rows.length} cited, written to ${OUT}`);
