/* Greedy generation from the JS kernel, for comparison with PyTorch.

Called as: node out/gen_run.js <weights.js> "<prompt>" <n_new>
Prints {"tokens": [ids...], "text": "..."}.
 */
'use strict';
const fs = require('fs');
const path = require('path');
const PPW = require(path.join(__dirname, 'kernel.js'));

const weightsPath = process.argv[2];
const prompt = process.argv[3];
const nNew = parseInt(process.argv[4] || '40', 10);

const src = fs.readFileSync(weightsPath, 'utf8');
const m = src.match(/PPW_B64\s*=\s*'([A-Za-z0-9+/=]+)'/);
if (!m) { console.error('no PPW_B64 in ' + weightsPath); process.exit(2); }

const eng = PPW.buildEngine(m[1]);
const r = eng.generate(prompt, nNew, 1);
process.stdout.write(JSON.stringify(r));
