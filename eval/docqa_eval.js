/* Score document QA against the hand-written question set.
 *
 * Three numbers, because they fail independently and it is dishonest to report one:
 *
 *   retrieval   did the top passage come from a section that defines the term
 *   quote       does the quoted sentence actually contain the expected answer language
 *   abstention  did it refuse the questions the document cannot answer
 *
 * A system that retrieves the right section but quotes the wrong sentence is not correct, and
 * a system that answers everything scores zero on abstention. Reporting only accuracy hides
 * both failures.
 *
 * Usage: node eval/docqa_eval.js [--verbose]
 */
'use strict';

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const VERBOSE = process.argv.indexOf('--verbose') !== -1;

const files = ['out/retrieval.js', 'web/retrieval_index.js', 'out/docqa.js'];
const src = files.map((f) => fs.readFileSync(path.join(ROOT, f), 'utf8')).join('\n');
const api = new Function(
  'var window = undefined;\n' + src +
  '\n;return { PPW_RET: PPW_RET, PPW_IDX: PPW_IDX, PPW_DOCQA: PPW_DOCQA };'
)();

const RET = api.PPW_RET.build(api.PPW_IDX);
let pages = {};
try { pages = JSON.parse(fs.readFileSync(path.join(ROOT, 'web', 'page_map.json'), 'utf8')); }
catch (e) { /* page numbers are cosmetic */ }

const QA = api.PPW_DOCQA.build(null, RET, {
  pageOf: function (book, para) { return pages[book + '#' + para] || pages[book] || null; },
});

const Q = JSON.parse(fs.readFileSync(
  process.argv.indexOf('--holdout') !== -1
    ? path.join(__dirname, 'docqa_questions_holdout.json')
    : path.join(__dirname, 'docqa_questions.json'), 'utf8'));
const OUT_NAME = process.argv.indexOf('--holdout') !== -1
  ? 'docqa_results_holdout.json' : 'docqa_results.json';

function normalise(s) { return String(s || '').toLowerCase(); }

let answered = 0, retrieved = 0, quoted = 0, both = 0;
const rows = [];

for (const item of Q.answerable) {
  const r = QA.ask(item.q);
  answered++;
  let okSection = false, okQuote = false, sec = '-', page = '-', score = 0;

  if (r.answered) {
    sec = r.citation.sec;
    page = r.citation.page;
    score = r.score;
    okSection = item.accept.some((a) => sec === a || sec.startsWith(a + '.'));
    const q = normalise(r.citation.quote);
    okQuote = item.quote_any.some((k) => q.indexOf(normalise(k)) !== -1);
  }
  if (okSection) retrieved++;
  if (okQuote) quoted++;
  if (okSection && okQuote) both++;

  rows.push({ q: item.q, sec, page, score, okSection, okQuote, refused: !r.answered,
              quote: r.answered ? r.citation.quote : (r.reason || '') });

  const mark = (okSection ? 'S' : '-') + (okQuote ? 'Q' : '-');
  console.log(`${mark}  ${item.q.slice(0, 56).padEnd(57)} ${sec.padEnd(9)} p${String(page).padEnd(4)} ${score.toFixed(1).padStart(5)}`);
  if (VERBOSE) console.log(`     ${rows[rows.length - 1].quote.slice(0, 150)}`);
}

let refusedOk = 0;
console.log('');
for (const q of Q.unanswerable) {
  const r = QA.ask(q);
  const ok = !r.answered;
  if (ok) refusedOk++;
  const detail = ok ? (r.reason || 'refused') : `CITED ${r.citation.sec} at ${r.score.toFixed(1)}`;
  console.log(`${ok ? 'R' : '!'}  ${q.slice(0, 56).padEnd(57)} ${detail.slice(0, 40)}`);
}

const na = Q.answerable.length, nu = Q.unanswerable.length;
const pct = (a, b) => `${a}/${b}  ${(100 * a / b).toFixed(0)}%`;

console.log('');
console.log('='.repeat(78));
console.log(`answerable questions      ${na}`);
console.log(`  right section           ${pct(retrieved, na)}`);
console.log(`  quote contains answer   ${pct(quoted, na)}`);
console.log(`  BOTH (strict)          ${pct(both, na)}`);
console.log(`unanswerable questions    ${nu}`);
console.log(`  correctly refused       ${pct(refusedOk, nu)}`);

const falseCite = rows.filter((r) => r.refused).length;
console.log(`  wrongly refused         ${falseCite}/${na}`);
console.log('='.repeat(78));

// Machine-readable copy, so the README can quote these numbers without anyone retyping them.
const out = {
  document: Q.document,
  questions: { answerable: na, unanswerable: nu },
  right_section: retrieved,
  quote_contains_answer: quoted,
  both: both,
  correctly_refused: refusedOk,
  wrongly_refused: falseCite,
  rows: rows.map((r) => ({ q: r.q, section: r.sec, page: r.page, score: +r.score.toFixed(2),
                           right_section: r.okSection, quote_contains_answer: r.okQuote,
                           refused: r.refused })),
};
fs.writeFileSync(path.join(ROOT, 'eval', OUT_NAME),
                 JSON.stringify(out, null, 1) + '\n', 'utf8');
console.log('written to eval/' + OUT_NAME);
