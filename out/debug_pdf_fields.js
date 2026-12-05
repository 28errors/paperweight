/* Why does ppwAsk see the same prompt every time?
 *
 * Checks whether the driver captured `this` correctly and whether writes through
 * ppwField reach the stub. The suspicion is that `var PPWDOC = this;` at document
 * scope captured something other than the object we call with.
 */
'use strict';
const path = require('path');
const { execFileSync } = require('child_process');

const pdfPath = process.argv[2];
const script = execFileSync(process.env.PPW_PYTHON || 'python3',
  [path.join(__dirname, 'extract_script.py'), pdfPath],
  { encoding: 'utf8', maxBuffer: 128 * 1024 * 1024 });

const fields = { prompt: 'FIRST', output: '', source: '', diag: '' };
const fakeDoc = {
  getField: function (n) {
    return {
      get value() { return fields[n]; },
      set value(v) { fields[n] = v; console.log('   [set] ' + n + ' = ' + JSON.stringify(v).slice(0, 40)); },
    };
  },
};

const probe = new Function(script + `
ppwField('prompt').value = 'SECOND';
console.log('after write, field is :', JSON.stringify(ppwField('prompt').value));
console.log('PPWDOC === fakeDoc    :', PPWDOC === (typeof fakeDoc !== 'undefined' ? fakeDoc : null));
return { seen: ppwField('prompt').value, hasAsk: typeof ppwAsk };
`);
const r = probe.call(fakeDoc);
console.log('probe returned        :', JSON.stringify(r));
console.log('fields.prompt now     :', JSON.stringify(fields.prompt));
