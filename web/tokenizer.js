/* paperweight tokeniser, word level, ES5.
 *
 * Must agree with train/prepare_word.py exactly, or the weights decode to the
 * wrong text. The regex is split into a hand-written scanner because Acrobat's
 * engine does not reliably support lookahead, and a silent mismatch here would
 * look like a broken model.
 *
 * Round trip rule, which is what the is_word flag in the vocab is for:
 *
 *   word tokens      joined with a single space
 *   other tokens     attached to whatever came before, no space
 *
 * "i don't know," -> ["i","don","'","t","know",","] -> "i don't know,"
 */
var PPW_TOK = (function () {
  'use strict';

  function isAlpha(c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'); }

  function scan(text) {
    var out = [], i = 0, n = text.length, start;
    while (i < n) {
      var c = text.charAt(i);
      if (isAlpha(c)) {
        start = i;
        while (i < n && isAlpha(text.charAt(i))) i++;
        out.push(text.substring(start, i));
      } else if (c === ' ') {
        i++;
      } else {
        out.push(c);
        i++;
      }
    }
    return out;
  }

  function build(vocab, isWord) {
    var stoi = {}, itos = vocab, i;
    for (i = 0; i < vocab.length; i++) stoi[vocab[i]] = i;
    var unk = stoi['<unk>'] === undefined ? 2 : stoi['<unk>'];

    function encode(text) {
      var toks = scan(text), ids = [], k, id;
      for (k = 0; k < toks.length; k++) {
        id = stoi[toks[k]];
        ids.push(id === undefined ? unk : id);
      }
      return ids;
    }

    /* Join rule, and why it has to be a rule rather than a per-token flag:

         glue token   attached directly to the previous token, always
         word token   a space before it, UNLESS the previous token is glue that
                      binds tightly

       A glue token binds tightly when it joins a word in two, rather than
       ending one. In practice that is an apostrophe, a hyphen, or a full stop
       directly followed by a digit (a decimal point in the normalised text).

       Getting this wrong is not subtle but it is easy to miss:
         naive "space before every word"  -> i don' t know
         naive "never space after glue"   -> down,down,down.and so
       Both of those have been the behaviour of this file at some point. */
    function bindsTight(glueTok, nextTok) {
      if (!nextTok) return false;
      if (glueTok === "'" || glueTok === '-') return true;
      if (glueTok === '.') return nextTok >= '0' && nextTok <= '9';
      return false;
    }

    function decode(ids) {
      var s = '', k, id, t, prevGlue = null;
      for (k = 0; k < ids.length; k++) {
        id = ids[k];
        t = itos[id];
        if (t === undefined || t.charAt(0) === '<') continue;
        if (isWord[id]) {
          if (s && !(prevGlue !== null && bindsTight(prevGlue, t.charAt(0)))) s += ' ';
          s += t;
          prevGlue = null;
        } else {
          s += t;
          prevGlue = t;
        }
      }
      return s;
    }

    return { encode: encode, decode: decode, scan: scan, size: itos.length };
  }

  return { build: build, scan: scan };
})();

if (typeof module !== 'undefined' && module.exports) { module.exports = PPW_TOK; }
