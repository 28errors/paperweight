/* Print a completion at a few temperatures so the effect of sampling is visible. */
'use strict';
const fs = require('fs');
const path = require('path');
const PPW = require(path.join(__dirname, 'kernel.js'));

const weights = process.argv[2] || 'weights.js';
const prompt = process.argv[3] || 'alice was';
const nNew = parseInt(process.argv[4] || '50', 10);

// Absolute paths are used as given; bare names resolve next to this file.
const weightsPath = path.isAbsolute(weights) ? weights : path.join(__dirname, weights);
const src = fs.readFileSync(weightsPath, 'utf8');
const m = src.match(/PPW_B64\s*=\s*'([A-Za-z0-9+/=]+)'/);
if (!m) { console.error('no PPW_B64'); process.exit(2); }
const eng = PPW.buildEngine(m[1]);

const temps = process.argv.slice(5).map(Number);
const list = temps.length ? temps : [0, 0.5, 0.8, 1.0];

for (const t of list) {
  const r = eng.generate(prompt, nNew, t, t > 0 ? 8 : 0);
  console.log(`T=${t.toFixed(1)}  ${JSON.stringify(r.text)}`);
}
