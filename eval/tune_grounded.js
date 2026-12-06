/* Pick a sampling temperature for GROUNDED answers by measuring grounding, not vibes.
 *
 * The 0.9 default was tuned for free continuation, where drift is the point. A grounded
 * answer has the opposite requirement: stay close to the retrieved passage so the reply is
 * traceable to the page it cites. At 0.9 the model wanders off the passage, which is why
 * the citation check reported one shared content term out of dozens.
 *
 * So this runs the same questions at several temperatures and scores, for each:
 *   overlap   distinct content terms shared between the answer and the passage
 *   ratio     overlap / distinct content terms in the answer
 *   repeat    whether the answer just echoes the passage verbatim
 *
 * A good grounded setting maximises ratio without collapsing into a verbatim echo, because
 * an echo is not generation and would make the demo look like a lookup table.
 */
'use strict';
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const load = f => fs.readFileSync(path.join(ROOT, f), 'utf8');

const src = [
  'out/kernel.js', 'out/retrieval.js', 'out/grounded.js',
].map(load).join('\n');
const encoder = load('web/retrieval_index.js');
const weights = load('pdf/weights.js');
const B64 = /var PPW_B64 = '([^']+)'/.exec(weights)[1];

const G = (new Function(src + '\n' + encoder + '\n; return {' +
  'PPW: PPW, RET: PPW_RET, RAG: PPW_RAG, IDX: PPW_IDX};'))();
const engine = G.PPW.buildEngine(B64);
const retriever = G.RET.build(G.IDX);

const STOP = new Set(('the a an and or but if then so of to in on at for with was were is are ' +
  'be been being he she it they them his her their him you i we me my our your this that these ' +
  'those as not no do does did had has have will would can could there here when what who why ' +
  'how all one two very just said').split(' '));

const terms = s => (String(s).toLowerCase().match(/[a-z0-9]+/g) || []).filter(w => !STOP.has(w));

const QUESTIONS = [
  'what did the little girl find',
  'why was the dog sad',
  'what did the boy learn',
  'what happened to the bird',
  'how did the girl help her friend',
  'what did timmy do at school',
];

const TEMPS = [0.3, 0.5, 0.7, 0.9];

function score(passage, answer) {
  const p = new Set(terms(passage));
  const a = terms(answer);
  const uniq = new Set(a);
  let overlap = 0;
  uniq.forEach(w => { if (p.has(w)) overlap++; });
  const ratio = uniq.size ? overlap / uniq.size : 0;
  // verbatim echo: how much of the passage's own word sequence reappears
  const pw = passage.toLowerCase().split(/\s+/);
  const aw = answer.toLowerCase().split(/\s+/);
  let best = 0;
  for (let n = 4; n <= 8; n++) {
    for (let i = 0; i + n <= aw.length; i++) {
      const g = aw.slice(i, i + n).join(' ');
      if (passage.toLowerCase().includes(g)) best = Math.max(best, n);
    }
  }
  return { overlap, uniq: uniq.size, ratio, echo: best };
}

console.log('grounding by temperature (distinct content terms shared with the cited passage)\n');

const rows = [];
for (const t of TEMPS) {
  const rag = G.RAG.build(engine, retriever, { maxNew: 40, temperature: t, topK: 8 });
  let sumRatio = 0, sumOverlap = 0, sumUniq = 0, answered = 0, maxEcho = 0;
  const details = [];

  for (const q of QUESTIONS) {
    const r = rag.ask(q);
    if (!r.answered) continue;
    answered++;
    const s = score(r.citation.text, r.answer);
    sumRatio += s.ratio;
    sumOverlap += s.overlap;
    sumUniq += s.uniq;
    maxEcho = Math.max(maxEcho, s.echo);
    details.push({ q, s, text: r.answer.slice(0, 70) });
  }

  const avgRatio = answered ? sumRatio / answered : 0;
  rows.push({ t, answered, avgRatio, sumOverlap, sumUniq, maxEcho, details });
  console.log(`T=${t}  answered ${answered}/${QUESTIONS.length}  ` +
    `mean overlap ${(sumOverlap / Math.max(sumUniq, 1) * 100).toFixed(1)}%  ` +
    `longest verbatim echo ${maxEcho}w`);
}

console.log('\nbest setting is the highest overlap that is not a verbatim echo:\n');
const usable = rows.filter(r => r.maxEcho < 12 && r.answered >= 4);
usable.sort((a, b) => b.avgRatio - a.avgRatio);
const win = usable[0];
if (win) {
  console.log(`  T=${win.t}  overlap ${(win.avgRatio * 100).toFixed(1)}%  echo ${win.maxEcho}w`);
  console.log('\n  sample answers at that setting:');
  win.details.slice(0, 4).forEach(d => console.log(`    ${d.q}\n      -> ${d.text}`));
} else {
  console.log('  none passed the constraints; report the raw table instead');
}

const out = rows.map(r => ({
  temperature: r.t, answered: r.answered,
  mean_overlap: +(r.sumOverlap / Math.max(r.sumUniq, 1)).toFixed(4),
  longest_echo_words: r.maxEcho,
}));
fs.writeFileSync(path.join(ROOT, 'eval', 'grounded_temperature.json'),
  JSON.stringify({ questions: QUESTIONS.length, results: out }, null, 1));
console.log('\nwrote eval/grounded_temperature.json');
