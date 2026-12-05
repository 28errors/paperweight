/* Is the blob actually carrying is_word flags? */
'use strict';
const fs = require('fs');
const path = require('path');
const PPW = require(path.join(__dirname, 'kernel.js'));

const w = process.argv[2];
const src = fs.readFileSync(path.isAbsolute(w) ? w : path.join(__dirname, w), 'utf8');
const m = src.match(/PPW_B64\s*=\s*'([A-Za-z0-9+/=]+)'/);
const eng = PPW.buildEngine(m[1]);
const words = eng.isWord.reduce((a, b) => a + b, 0);
console.log('vocab size   ', eng.vocab.length);
console.log('isWord sum   ', words);
console.log('first 12     ', JSON.stringify(eng.vocab.slice(0, 12)));
console.log('first 12 flag', JSON.stringify(eng.isWord.slice(0, 12)));
console.log('decode test  ', JSON.stringify(eng.decode([100, 101, 102, 103])));
