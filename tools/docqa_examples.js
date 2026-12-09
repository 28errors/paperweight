/* Generate the example cards for the page from the document QA module.
 *
 * The cards are output, not prose. If retrieval changes, this regenerates and the page follows;
 * nothing on the page is typed by hand, so the site cannot drift from what the build does.
 *
 * Usage: node tools/docqa_examples.js
 */
'use strict';

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const src = ['out/retrieval.js', 'web/retrieval_index.js', 'out/docqa.js']
  .map((f) => fs.readFileSync(path.join(ROOT, f), 'utf8')).join('\n');
const api = new Function(
  'var window = undefined;\n' + src +
  '\n;return { PPW_RET: PPW_RET, PPW_IDX: PPW_IDX, PPW_DOCQA: PPW_DOCQA };'
)();

const RET = api.PPW_RET.build(api.PPW_IDX);
let pages = {};
try { pages = JSON.parse(fs.readFileSync(path.join(ROOT, 'web', 'page_map.json'), 'utf8')); }
catch (e) { /* cosmetic */ }

const QA = api.PPW_DOCQA.build(null, RET, {
  pageOf: (book, para) => pages[book + '#' + para] || pages[book] || null,
});

const ASK = [
  'what does Content-Type indicate',
  'which status code means not found',
  'when is 403 Forbidden used',
  'how long should a client wait before retrying',
  'what is an idempotent method',
  'what does 206 Partial Content mean',
  'when is 304 Not Modified used',
  'which methods are safe',
  'what is the purpose of the Host header',
  'what does the Vary header do',
];

const REFUSE = [
  'how do i bake sourdough bread',
  'what is the capital of mongolia',
];

function clip(s, n) {
  s = String(s || '').replace(/\s+/g, ' ').trim();
  if (s.length <= n) return s;
  const cut = s.slice(0, n);
  return cut.slice(0, cut.lastIndexOf(' ')) + '...';
}

const cited = [];
for (const q of ASK) {
  const r = QA.ask(q);
  if (!r.answered) {
    console.error(`  ! expected an answer, got a refusal: ${q}`);
    continue;
  }
  cited.push({
    q,
    sec: r.citation.sec,
    title: r.citation.title,
    page: r.citation.page,
    score: Math.round(r.score * 100) / 100,
    quote: clip(r.citation.quote, 230),
    context: clip(r.citation.text, 150),
  });
}

const refused = [];
for (const q of REFUSE) {
  const r = QA.ask(q);
  if (r.answered) {
    console.error(`  ! expected a refusal, got a citation: ${q}`);
    continue;
  }
  refused.push({ q, reason: r.reason });
}

const data = { cited, refused };
const out = path.join(ROOT, 'out', 'examples.json');
fs.writeFileSync(out, JSON.stringify(data, null, 1) + '\n', 'utf8');

const embed = 'var EXAMPLES = ' + JSON.stringify(data, null, 2) + ';\n';
fs.writeFileSync(path.join(ROOT, 'out', 'examples_embed.js'), embed, 'utf8');

console.log(`cited ${cited.length}, refused ${refused.length}`);
for (const c of cited) console.log(`  sec ${c.sec.padEnd(8)} p${String(c.page).padEnd(4)} bm25 ${String(c.score).padStart(5)}  ${c.q}`);
for (const r of refused) console.log(`  refused                    ${r.q}`);
