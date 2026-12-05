/* Parity harness: run one prompt through the JS kernel and print the logits.
 *
 * Called as:  node out/parity_run.js <weights.js> "<prompt>"
 *
 * Kept as a real file rather than generated from Python so that escaping bugs in
 * a Python f-string can never be mistaken for bugs in the kernel.
 */
'use strict';
const fs = require('fs');
const path = require('path');
const PPW = require(path.join(__dirname, 'kernel.js'));

const weightsPath = process.argv[2];
const prompt = process.argv[3];

const src = fs.readFileSync(weightsPath, 'utf8');
const m = src.match(/PPW_B64\s*=\s*'([A-Za-z0-9+/=]+)'/);
if (!m) {
  console.error('no PPW_B64 literal in ' + weightsPath);
  process.exit(2);
}

const eng = PPW.buildEngine(m[1]);
const logits = eng.nextLogits(prompt);
process.stdout.write(JSON.stringify({
  logits: logits,
  cfg: eng.cfg,
  weights_loaded: eng.weights_loaded,
}));
