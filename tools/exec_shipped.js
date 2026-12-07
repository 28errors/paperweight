/* Execute the JavaScript exactly as it sits in the shipped PDF, against a stub of the
 * reader's field API.
 *
 * This is the deterministic proof that the document works. Screenshots through a headless
 * viewer gave contradictory answers all session, so the check that counts is: extract the
 * real script bytes out of the PDF, eval them with a fake `this.getField(...)`, then call
 * the same entry point a Format handler calls and inspect the fields it wrote.
 *
 * Usage: node tools/exec_shipped.js pdf/paperweight.pdf "prompt text" 60 go|ask
 */
'use strict';

const fs = require('fs');
const { execFileSync } = require('child_process');

const PDF = process.argv[2] || 'pdf/paperweight.pdf';
const PROMPT = process.argv[3] || 'once upon a time there was a little';
const N = parseInt(process.argv[4] || '60', 10);
const ENTRY = process.argv[5] || 'go';

// The extractor is a Python one-liner because pikepdf only exists in the project venv.
const script = execFileSync(
  '/home/onfoe/.venvs/pageproof/bin/python',
  ['out/extract_script.py', PDF],
  { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 }
);

console.log(`extracted ${script.length} bytes of script from ${PDF}`);

// A minimal stand-in for the Acrobat field API: named fields with read/write values.
const store = {
  prompt: PROMPT,
  output: '',
  cited_source: '',
  diag: 'not run',
};

const fieldStub = {
  getField(name) {
    if (!(name in store)) store[name] = '';
    return {
      get value() { return store[name]; },
      set value(v) { store[name] = String(v); },
    };
  },
};

// The script declares functions at top level. Wrap it in a function whose `this` is the
// field stub, then return the entry points so we can call one the way a handler would.
let entry;
try {
  const body =
    script +
    '\n;return { ask: typeof ppwAsk === "function" ? ppwAsk : null,' +
    ' go: typeof ppwGo === "function" ? ppwGo : null,' +
    ' init: typeof ppwInit === "function" ? ppwInit : null };';
  const factory = new Function(body);
  entry = factory.call(fieldStub);
} catch (err) {
  console.log('EVAL FAILED:', err.message);
  process.exit(1);
}

console.log('script evaluated, entry points:',
  Object.keys(entry).filter((k) => entry[k]).join(', ') || 'none');

if (!entry[ENTRY]) {
  console.log(`no ${ENTRY} entry point exported`);
  process.exit(1);
}

const t0 = Date.now();
try {
  entry[ENTRY](N);
} catch (err) {
  console.log(`${ENTRY}() threw:`, err.message);
  process.exit(1);
}
const ms = Date.now() - t0;

console.log('');
console.log('output  =', JSON.stringify(store.output));
console.log('cited   =', JSON.stringify(store.cited_source).slice(0, 300));
console.log('diag    =', JSON.stringify(store.diag));
console.log('elapsed =', ms, 'ms');
