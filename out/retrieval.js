/* paperweight retrieval: BM25 over passages, ES5, no dependencies.
 *
 * Why BM25 and not cosine similarity:
 *   A embedding search would need a second model inside the PDF, and the whole
 *   point is that there is one small model and nothing else. BM25 scores a query
 *   against passages using only term counts, so it costs a few thousand integer
 *   comparisons and no weights at all.
 *
 * Why the index carries only document frequencies:
 *   Storing per-passage term frequencies would roughly double the printed size for
 *   a ranking difference nobody can perceive at 420 passages. The scorer recomputes
 *   term frequency on the fly from the passage text, which is already resident.
 *
 * Must agree with train/build_index.py on tokenisation. Any divergence degrades
 * ranking silently, so eval/retrieval_parity.py checks the top result matches.
 */
var PPW_RET = (function () {
  'use strict';

  var K1 = 1.4;    // term-frequency saturation; the usual 1.2-2.0 band
  var B = 0.75;    // length normalisation

  function isAlpha(c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'); }

  /* Same scanner as the word tokeniser: runs of letters/digits, single chars. */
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

  /* build(index) where index = {vocab, df, passages, avg_words}
   * vocab/df arrive as parallel arrays so the JSON stays small. */
  function build(index) {
    var vocab = index.vocab, df = index.df, passages = index.passages;
    var N = passages.length;
    var avgWords = index.avg_words || 46;

    var dfOf = {};
    for (var i = 0; i < vocab.length; i++) dfOf[vocab[i]] = df[i];

    /* Pre-tokenise once. Without this every query re-scans all 420 passages,
     * which is the difference between instant and sluggish inside a PDF. */
    var toks = [], lens = [], cou = [];
    for (var p = 0; p < N; p++) {
      var t = scan(passages[p].text);
      var m = {};
      for (var k = 0; k < t.length; k++) {
        m[t[k]] = (m[t[k]] || 0) + 1;
      }
      toks.push(t);
      lens.push(t.length);
      cou.push(m);
    }

    /* IDF with the usual +0.5 smoothing. A term absent from the index scores 0
     * rather than crashing, because users type words the corpus never had. */
    function idf(term) {
      var d = dfOf[term];
      if (d === undefined) return 0;
      return Math.log(1 + (N - d + 0.5) / (d + 0.5));
    }

    function score(queryTerms, p) {
      var s = 0, len = lens[p], norm = 1 - B + B * (len / avgWords);
      for (var q = 0; q < queryTerms.length; q++) {
        var term = queryTerms[q];
        var f = cou[p][term];
        if (!f) continue;
        s += idf(term) * (f * (K1 + 1)) / (f + K1 * norm);
      }
      return s;
    }

    /* search(query, k) -> [{passage index, score, passage}] sorted descending */
    function search(query, k) {
      var qt = scan(String(query || ''));
      var uniq = {}, terms = [], seen = 0;
      for (var i = 0; i < qt.length; i++) {
        var t = qt[i];
        if (t.length < 2 && t !== '.' && t !== '?' && t !== '!') continue;
        if (uniq[t]) continue;                 // query term frequency is ignored
        uniq[t] = 1;                           // on purpose: repetition in a short
        terms.push(t);                         // query says nothing about importance
        seen++;
      }
      if (!terms.length) return [];

      var scored = [];
      for (var p = 0; p < N; p++) {
        var s = score(terms, p);
        if (s > 0) scored.push({ i: p, score: s });
      }
      // Score first, then ascending index. Ties are common for queries whose
      // terms are mostly out of vocabulary, and an unstable order there makes the
      // cited passage look arbitrary. eval/retrieval_parity.py pins this.
      scored.sort(function (a, b) {
        return (b.score - a.score) || (a.i - b.i);
      });
      var out = [];
      for (var j = 0; j < Math.min(k || 3, scored.length); j++) {
        var p = scored[j].i;
        out.push({ i: p, score: scored[j].score, passage: passages[p] });
      }
      return out;
    }

    return {
      search: search,
      size: N,
      scan: scan,
      /* exposed so grounded.js can ask "how rare is this term", which is what
       * separates a real question from a stopword coincidence */
      idfOf: idf,
      dfOf: function (t) { return dfOf[t]; }
    };
  }

  return { build: build, scan: scan };
})();

if (typeof module !== 'undefined' && module.exports) { module.exports = PPW_RET; }
