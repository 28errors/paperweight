/* Ask the shipped RFC index a few questions and print exactly what comes back.
 *
 * This is the same module the page and the PDF use, driven from Node so the answer can be read
 * without a browser. Nothing here is generated: the quote is copied out of the passage.
 *
 * Usage: node tools/docqa_ask.js "your question" [more questions...]
 *        node tools/docqa_ask.js            (runs the built-in sample)
 */
'use strict';

const fs = require('fs');
const path = require('path');

const files = [
  'out/retrieval.js',
  'web/retrieval_index.js',
  'out/docqa.js',
];

const src = files.map((f) => fs.readFileSync(path.join(__dirname, '..', f), 'utf8')).join('\n');
const api = new Function(
  'var window = undefined;\n' + src +
  '\n;return { PPW_RET: PPW_RET, PPW_IDX: PPW_IDX, PPW_DOCQA: PPW_DOCQA };'
)();

const RET = api.PPW_RET.build(api.PPW_IDX);

let pages = {};
try {
  pages = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'web', 'page_map.json'), 'utf8'));
} catch (e) { /* page numbers are cosmetic here */ }

const QA = api.PPW_DOCQA.build(null, RET, {
  pageOf: function (book, para) { return pages[book + '#' + para] || pages[book] || null; },
});

const qs = process.argv.slice(2);
const list = qs.length ? qs : [
  'what does Content-Type indicate',
  'which status code means not found',
  'how long should a client wait before retrying',
  'what is a trailer field',
  'how do i bake sourdough bread',
  'what is the population of peru',
];

for (const q of list) {
  const r = QA.ask(q);
  console.log('='.repeat(84));
  console.log('Q:', q);
  if (r.answered) {
    const c = r.citation;
    console.log(`  section : ${c.sec}  ${c.title}`);
    console.log(`  page    : ${c.page}`);
    console.log(`  bm25    : ${r.score.toFixed(2)}   rare terms matched: ${r.rareMatched}/${r.rareTerms}`);
    console.log(`  quote   : ${c.quote}`);
  } else {
    console.log(`  REFUSED : ${r.reason}`);
    console.log(`  score   : ${(r.bestScore || 0).toFixed(2)}   rare matched: ${r.rareMatched || 0}   candidates: ${r.candidates}`);
  }
}
