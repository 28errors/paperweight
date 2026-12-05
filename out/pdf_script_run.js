/* Execute the JavaScript exactly as it sits inside the PDF.
 *
 * This is the closest thing to opening the file in Acrobat that can run on a
 * machine without Acrobat. It pulls /AA/Open out of the PDF, evaluates it, and
 * calls ppwGo against a stub object that mimics the Acrobat field API. If this
 * prints text, the shipped document decoded its own weights and generated.
 *
 * Usage: node out/pdf_script_run.js ../pdf/paperweight.pdf "alice was" 40
 */
'use strict';
const path = require('path');
const { execFileSync } = require('child_process');

const pdfPath = process.argv[2];
const prompt = process.argv[3] || 'alice was';
const nNew = parseInt(process.argv[4] || '40', 10);

// pikepdf is only in the venv on the Linux side, so extraction is a separate
// helper call rather than inline JS. Keeps this file dependency free.
const extractor = path.join(__dirname, 'extract_script.py');
const python = process.env.PPW_PYTHON || 'python3';
const script = execFileSync(python, [extractor, pdfPath], {
  encoding: 'utf8', maxBuffer: 64 * 1024 * 1024,
});

// Minimal Acrobat field API.
const fieldValues = { prompt: prompt, output: '', diag: 'not run' };
const fakeThis = {
  getField: function (n) {
    if (!(n in fieldValues)) throw new Error('no such field: ' + n);
    return {
      get value() { return fieldValues[n]; },
      set value(v) { fieldValues[n] = v; },
    };
  },
};

// The PDF script is not a module; it expects to run at document scope with
// One evaluation only. Evaluating the script twice gives the second copy a fresh
// `this`, so ppwGo would run against a document object with no getField and fail
// silently inside its own try/catch. The call is appended to the same script.
const run = new Function(script + '\nppwErr(""); ppwGo(' + nNew + ');');
run.call(fakeThis);

console.log('diag            :', fieldValues.diag);
console.log('completion      :', JSON.stringify(fieldValues.output));
process.exit(fieldValues.output ? 0 : 1);
