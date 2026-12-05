/* Execute the PDF's own script and drive ppwAsk, exactly as Acrobat would.
 *
 * This is the proof that matters: the shipped byte stream, not a source copy.
 * Extracts /AA/Open, evaluates it against a stub of Acrobat's field API, calls
 * ppwAsk, and prints the three fields a reader would see.
 *
 * Usage: node out/pdf_ask_run.js ../pdf/paperweight.pdf "query"
 */
'use strict';
const path = require('path');
const { execFileSync } = require('child_process');

const pdfPath = process.argv[2];
const query = process.argv[3] || 'a white rabbit with pink eyes';

const extractor = path.join(__dirname, 'extract_script.py');
const python = process.env.PPW_PYTHON || 'python3';
const script = execFileSync(python, [extractor, pdfPath], {
  encoding: 'utf8', maxBuffer: 128 * 1024 * 1024,
});

const fields = { prompt: query, output: '', source: '', diag: 'not run' };
const fakeDoc = {
  getField: function (n) {
    if (!(n in fields)) throw new Error('no such field: ' + n);
    return {
      get value() { return fields[n]; },
      set value(v) { fields[n] = v; },
    };
  },
};

// One evaluation. Acrobat runs the whole /AA/Open stream at document scope, then
// the button's /A /JS calls ppwAsk. Both happen inside the same script instance.
// The prompt field must be set BEFORE ppwAsk reads it, which is what a person
// typing into the form and then clicking does.
const run = new Function(script +
  '\nppwField("prompt").value = ' + JSON.stringify(fields.prompt) + ';' +
  '\nppwAsk(45);');
run.call(fakeDoc);

console.log('query    ' + JSON.stringify(query));
console.log('answer   ' + JSON.stringify(fields.output));
console.log('source   ' + JSON.stringify(fields.source));
console.log('diag     ' + JSON.stringify(fields.diag));
process.exit(fields.output ? 0 : 1);
