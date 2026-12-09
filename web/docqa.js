/* paperweight document QA: answer a question by quoting the document, not by generating.
 *
 * Why this exists as a separate module from grounded.js:
 *   grounded.js conditions the 552K model on a retrieved passage and prints what it writes.
 *   At this size that output is ungrammatical, which is fine when the point is a flourish and
 *   wrong when the point is answering a question about a specification. So this module returns
 *   the passage and the single sentence inside it that answers the question, verbatim, with the
 *   section and page it came from. Nothing here is invented, so nothing here can be wrong
 *   except the choice of passage, which the score and the page make checkable.
 *
 * The contract, in order of importance:
 *   1. If the document answers the question, quote the sentence that answers it.
 *   2. If it does not, say so and cite nothing. A wrong quote is worse than no answer.
 *   3. Never paraphrase. The caller may add a generated sentence afterwards, clearly labelled.
 */
var PPW_DOCQA = (function () {
  'use strict';

  var DEFAULTS = {
    topK: 4,
    /* Minimum BM25 for a citation. Off-topic questions against the shipped RFC index score
     * exactly 0, so this only has to reject weak on-topic matches. */
    minScore: 3.0,
    /* At least one query term this rare has to appear in the winning passage, otherwise a
     * question made of common words can "match" anything. */
    minRareIdf: 1.5,
    minRare: 1,
    /* Share of the question's distinctive terms that must appear in the winning passage.
     * Without this, "how do I bake sourdough bread" matched the word "how" and cited a
     * section on TCP connection management at a score high enough to pass. Function words are
     * excluded before this is computed, and so are words the corpus has never seen. */
    minCoverage: 0.5,
    /* Sentences shorter than this are headings and list fragments, not answers. */
    minSentenceWords: 5
  };

  function words(s) {
    var out = [], cur = '';
    for (var i = 0; i < s.length; i++) {
      var c = s.charAt(i).toLowerCase();
      var ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
      if (ok) cur += c;
      else if (cur) { out.push(cur); cur = ''; }
    }
    if (cur) out.push(cur);
    return out;
  }

  /* Sentence split that survives the abbreviations a specification is full of ("e.g.", "i.e.",
   * "cf.") by requiring the next character to be uppercase or a quote after the space. */
  function sentences(text) {
    var out = [], cur = '', i = 0, n = text.length;
    for (i = 0; i < n; i++) {
      cur += text.charAt(i);
      var c = text.charAt(i);
      if (c === '.' || c === '!' || c === '?') {
        /* "1." and "2." are list markers, not sentence ends. Splitting on them produced quotes
         * like "...until a match is found: 1." which is a fragment of a list, not an answer. */
        var prev = text.charAt(i - 1);
        var isListMarker = (c === '.' && prev >= '0' && prev <= '9');
        var rest = text.slice(i + 1).replace(/^[)\]]+/, '');
        var nextStartsSentence = /^\s+["(\[]?[A-Z0-9]/.test(rest);
        if (!isListMarker && (nextStartsSentence || i === n - 1)) {
          out.push(cur.trim());
          cur = '';
        }
      }
    }
    if (cur.trim()) out.push(cur.trim());
    return out;
  }

  function build(engine, ret, opts) {
    var o = {}, k;
    for (k in DEFAULTS) if (DEFAULTS.hasOwnProperty(k)) o[k] = DEFAULTS[k];
    if (opts) for (k in opts) if (opts.hasOwnProperty(k)) o[k] = opts[k];

    /* The page for a passage is supplied by the caller as a lookup function, because only the
     * caller knows whether it has a page map (web) or not (inside the PDF itself). */
    var pageOf = (opts && opts.pageOf) || function (book, para) { return null; };

    /* Rank the sentences inside a passage by how many rare query terms they contain. A passage
     * is often a whole subsection; the answer is usually one sentence in it, and quoting the
     * whole subsection buries the answer. */
    function bestSentence(passageText, terms) {
      var sents = sentences(passageText), best = null, bestScore = 0;
      for (var i = 0; i < sents.length; i++) {
        var s = sents[i];
        if (words(s).length < o.minSentenceWords) continue;
        var sw = words(s), seen = {}, score = 0;
        for (var w = 0; w < sw.length; w++) {
          var t = sw[w];
          if (seen[t]) continue;
          seen[t] = 1;
          for (var q = 0; q < terms.length; q++) {
            if (terms[q] === t) { score += ret.idfOf(t); break; }
          }
        }
        /* Prefer early sentences when scores tie: in a specification the defining sentence
         * comes first and the qualifications follow. */
        if (score > bestScore + 1e-9) { bestScore = score; best = s; }
      }
      return { sentence: best || passageText, score: bestScore };
    }

    function ask(question) {
      var q = String(question || '').replace(/^\s+|\s+$/g, '');
      if (!q) {
        return { answered: false, candidates: 0, reason: 'no question was asked' };
      }

      var hits = ret.search(q, o.topK);
      if (!hits.length) {
        return { answered: false, candidates: 0, reason: 'no passage in the document matched the question' };
      }

      var top = hits[0];

      /* Every content word in the question, whether or not the document contains it.
       *
       * This matters more than it looks. Filtering out unseen words first made "who won the
       * 2018 football world cup" look like a one-word question about "world", which it then
       * found and cited. Leaving the absent words in the denominator is what makes coverage
       * mean "how much of what you asked about is here" rather than "how much of what I happen
       * to have matches". */
      var all = words(q), content = [], seen = {};
      for (var i = 0; i < all.length; i++) {
        var t = all[i];
        if (t.length < 2 || seen[t]) continue;
        seen[t] = 1;
        if (ret.isStopword && ret.isStopword(t)) continue;
        content.push(t);
      }
      if (!content.length) {
        return { answered: false, candidates: hits.length, bestScore: top.score, rareMatched: 0,
                 reason: 'the question has no distinctive words to search on' };
      }

      var known = [], j;
      for (j = 0; j < content.length; j++) if (ret.idfOf(content[j]) > 0.001) known.push(content[j]);
      if (!known.length) {
        return { answered: false, candidates: hits.length, bestScore: top.score, rareMatched: 0,
                 reason: 'no words in that question appear in this document' };
      }

      var rareTerms = [];
      for (j = 0; j < content.length; j++) {
        if (ret.idfOf(content[j]) >= o.minRareIdf) rareTerms.push(content[j]);
      }

      var p = top.passage;
      var pw = words(p.text + ' ' + (p.title || '')), inPassage = {}, w;
      for (w = 0; w < pw.length; w++) inPassage[pw[w]] = 1;

      var matched = 0, rareMatched = 0;
      for (j = 0; j < content.length; j++) if (inPassage[content[j]]) matched++;
      for (j = 0; j < rareTerms.length; j++) if (inPassage[rareTerms[j]]) rareMatched++;
      var coverage = matched / content.length;

      /* A single distinctive word can carry a one-word question, but a multi-word question has
       * to land at least two of its words in the passage. One lucky word out of five is a
       * coincidence, not an answer. */
      var enoughWords = content.length === 1 ? matched >= 1 : matched >= 2;

      if (top.score < o.minScore || rareMatched < o.minRare ||
          coverage < o.minCoverage || !enoughWords) {
        return {
          answered: false,
          candidates: hits.length,
          bestScore: top.score,
          rareMatched: rareMatched,
          matched: matched,
          rareTerms: rareTerms.length,
          coverage: coverage,
          reason: 'the document contains no passage about this'
        };
      }

      var picked = bestSentence(p.text, content);
      return {
        answered: true,
        candidates: hits.length,
        score: top.score,
        citation: {
          sec: String(p.book).replace(/^sec\s+/, ''),
          title: p.title || '',
          para: p.para,
          page: pageOf(p.book, p.para),
          text: p.text,
          quote: picked.sentence
        },
        quoteScore: picked.score,
        rareMatched: rareMatched,
        matched: matched,
        rareTerms: rareTerms.length,
        coverage: coverage
      };
    }

    return { ask: ask, opts: o, sentences: sentences };
  }

  return { build: build };
})();

if (typeof module !== 'undefined' && module.exports) { module.exports = PPW_DOCQA; }
