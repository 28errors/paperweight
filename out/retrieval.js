/* paperweight retrieval: BM25 over passages, ES5, no dependencies.
 *
 * Why BM25 and not cosine similarity:
 *   An embedding search would need a second model inside the PDF, and the whole point is that
 *   there is one small model and nothing else. BM25 scores a query against passages using only
 *   term counts, so it costs a few thousand integer comparisons and no weights at all.
 *
 * Why the index carries only document frequencies:
 *   Storing per-passage term frequencies would roughly double the printed size for a ranking
 *   difference nobody can perceive at a few hundred passages. The scorer recomputes term
 *   frequency on the fly from the passage text, which is already resident.
 *
 * Must agree with the Python builders on tokenisation. Any divergence degrades ranking
 * silently, so eval/retrieval_parity.py checks that the top result matches.
 */
var PPW_RET = (function () {
  'use strict';

  var K1 = 1.4;    // term-frequency saturation; the usual 1.2-2.0 band
  var B = 0.75;    // length normalisation

  /* A section heading is the most informative short string in a specification, and it is
   * usually what a question names ("what does Content-Type indicate"). Indexed three extra
   * times so it outweighs body text, and not counted towards passage length so that BM25's
   * length normalisation does not immediately cancel the boost. */
  var TITLE_BOOST = 3;
  /* A bare number in a heading is an identifier, not a word. "206" appears in exactly one
   * heading in the document, so a query that mentions it and a section that is titled with it
   * is a match regardless of how the surrounding prose is worded. idf alone under-rates this
   * because idf is capped by corpus size. */
  var NUM_BOOST = 6.0;
  /* Weight on idf for each query word that also appears in the passage's heading. Scaled by
   * idf rather than flat, because a heading match on a rare token is near-conclusive: "206"
   * appears in the heading of exactly one section, while "content" appears in dozens. A flat
   * bonus could not tell those apart and let a vaguely relevant section outrank the real one. */
  var TITLE_MATCH = 1.0;
  /* Adjacent-pair match, as a share of the pair's combined idf. Phrase evidence that a bag of
   * words cannot see: "not found", "retry after", "content type". */
  var PAIR_WEIGHT = 0.5;
  /* An exact hyphenated run ("content-type") seen in a heading is strong evidence. Headers in
   * a protocol document are hyphenated names. */
  var HYPHEN_MATCH = 3.0;

  /* Function words only. A frequency cut was tried first and it dropped "content" (present in
   * 40% of RFC passages), which destroyed every Content-Type question. Content words must
   * survive; their rarity is already handled by idf. */
  var STOP = {};
  ('a an the of to in on at for and or but is are was were be been being am do does did '
    + 'what which who whom whose when where why how that this these those it its as by from '
    + 'with about into than then so such if no yes i me my we our you your he she they '
    + 'them him his her their there here can could should would may might must will shall '
    + 'tell explain mean means meaning difference between use used using').split(' ')
    .forEach(function (w) { STOP[w] = 1; });

  function isAlpha(c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'); }

  /* Plural and past-tense folding. Not a real stemmer: it only handles the suffixes that
   * actually blocked matches here ("representations" vs "representation", "methods" vs
   * "method"). It is applied to passages and queries alike, so what matters is that it is
   * consistent, not that it is linguistically right. */
  function norm(t) {
    if (t.length <= 3) return t;
    if (t.slice(-3) === 'ies' && t.length > 4) return t.slice(0, -3) + 'y';
    if (t.slice(-2) === 'ed' && t.length > 5) return t.slice(0, -2);
    if (t.charAt(t.length - 1) === 's' && t.charAt(t.length - 2) !== 's') return t.slice(0, -1);
    return t;
  }
  function isWordTok(t) { return !!t && isAlpha(t.charAt(0)); }

  /* Same scanner as the word tokeniser: runs of letters/digits, single chars.
   *
   * It lowercases first. Without that the scanner only accepted [a-z0-9], so every capital
   * letter was emitted as a standalone token: "The" became "T","he" and "ETag" became
   * "E","T","ag". Both sides were mangled consistently, which is why retrieval mostly worked,
   * but it threw away the first word of every sentence and made any capitalised header name
   * unmatchable. */
  function scan(text) {
    text = String(text == null ? '' : text).toLowerCase();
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

  /* Hyphenated runs in a token stream: ["content", "-", "type"] -> "content-type". */
  function hyphenRuns(t) {
    var out = {};
    for (var i = 0; i + 2 < t.length; i++) {
      if (isWordTok(t[i]) && t[i + 1] === '-' && isWordTok(t[i + 2])) {
        out[t[i] + '-' + t[i + 2]] = 1;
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

    /* Document frequency is recomputed from the passages themselves rather than read from
     * vocab/df, because those arrays are keyed by un-normalised terms. Counting here keeps
     * the normaliser honest: one source of truth, and no summed over-count when two surface
     * forms fold together. The cost is one pass over the corpus at load. */
    var dfOf = {};

    /* Pre-tokenise once. Without this every query re-scans all passages, which is the
     * difference between instant and sluggish inside a PDF. */
    var toks = [], lens = [], cou = [], titles = [], hruns = [];
    for (var p = 0; p < N; p++) {
      var t0 = scan(passages[p].text);
      var t = [];
      for (var z = 0; z < t0.length; z++) t.push(isWordTok(t0[z]) ? norm(t0[z]) : t0[z]);
      var m = {}, seenThis = {};
      for (var k = 0; k < t.length; k++) {
        m[t[k]] = (m[t[k]] || 0) + 1;
        if (!seenThis[t[k]]) { seenThis[t[k]] = 1; dfOf[t[k]] = (dfOf[t[k]] || 0) + 1; }
      }

      /* Optional: indices from the nursery-story edition carry no title, and then every
       * heading feature below is a no-op. */
      var heading = passages[p].title ? String(passages[p].title) : '';
      var hset = {}, hr = {};
      if (heading) {
        var ht0 = scan(heading);
        var ht = [];
        for (var z2 = 0; z2 < ht0.length; z2++) {
          ht.push(isWordTok(ht0[z2]) ? norm(ht0[z2]) : ht0[z2]);
        }
        for (var h = 0; h < ht.length; h++) {
          m[ht[h]] = (m[ht[h]] || 0) + TITLE_BOOST;
          if (isWordTok(ht[h]) && !STOP[ht[h]]) hset[ht[h]] = 1;
        }
        hr = hyphenRuns(ht);
        /* Deliberately not added to lens: the boost is a signal, not extra text. */
      }

      toks.push(t);
      lens.push(t.length);
      cou.push(m);
      titles.push(hset);
      hruns.push(hr);
    }

    /* IDF with the usual +0.5 smoothing. A term absent from the index scores 0 rather than
     * crashing, because users type words the corpus never had. */
    function idf(term) {
      var d = dfOf[term];
      if (d === undefined) return 0;
      return Math.log(1 + (N - d + 0.5) / (d + 0.5));
    }

    function score(terms, p) {
      var s = 0, len = lens[p], norm = 1 - B + B * (len / avgWords);
      for (var q = 0; q < terms.length; q++) {
        var term = terms[q];
        var f = cou[p][term];
        if (!f) continue;
        s += idf(term) * (f * (K1 + 1)) / (f + K1 * norm);
      }
      return s;
    }

    /* Phrase and heading evidence, scored separately from the bag of words. */
    function structural(terms, pairs, hyphens, p) {
      var bonus = 0, t = toks[p], i, q;

      if (titles[p]) {
        var idfSum = 0;
        for (q = 0; q < terms.length; q++) {
          if (titles[p][terms[q]]) {
            idfSum += idf(terms[q]);
            if (/^[0-9]+$/.test(terms[q])) bonus += NUM_BOOST;
          }
        }
        if (idfSum) bonus += TITLE_MATCH * idfSum;
      }

      for (q = 0; q < pairs.length; q++) {
        var a = pairs[q][0], b = pairs[q][1];
        if (!cou[p][a] || !cou[p][b]) continue;
        for (i = 0; i + 1 < t.length; i++) {
          if (t[i] === a && t[i + 1] === b) {
            bonus += PAIR_WEIGHT * (idf(a) + idf(b));
            break;
          }
        }
      }

      for (q = 0; q < hyphens.length; q++) {
        if (hruns[p][hyphens[q]]) bonus += HYPHEN_MATCH;
      }

      return bonus;
    }

    /* search(query, k) -> [{passage index, score, passage}] sorted descending */
    function search(query, k) {
      var qt = scan(String(query || ''));

      var uniq = {}, terms = [], pairs = [], hyphens = [];
      var prevWord = null;

      for (var i = 0; i < qt.length; i++) {
        var t = isWordTok(qt[i]) ? norm(qt[i]) : qt[i];
        if (isWordTok(t)) {
          if (t.length >= 2) {
            if (prevWord !== null) pairs.push([prevWord, t]);
            prevWord = t;
          }
          if (!uniq[t]) {
            uniq[t] = 1;
            /* Stopwords are dropped from the bag-of-words score but stay in the pair stream,
             * so "not found" is still recognised as a phrase. */
            if (!STOP[t]) terms.push(t);
          }
        } else if (t === '-') {
          /* "content-type": remember the run for an exact heading comparison. */
          if (prevWord && qt[i + 1] && isWordTok(qt[i + 1])) {
            hyphens.push(prevWord + '-' + qt[i + 1]);
          }
        }
      }

      /* If the query was nothing but function words, fall back to all of them rather than
       * returning no results at all. */
      if (!terms.length) for (var kk in uniq) if (uniq[kk]) terms.push(kk);
      if (!terms.length) return [];

      var scored = [];
      for (var p = 0; p < N; p++) {
        var s = score(terms, p);
        if (s > 0) s += structural(terms, pairs, hyphens, p);
        if (s > 0) scored.push({ i: p, score: s });
      }

      /* Score first, then ascending index. Ties are common for queries whose terms are mostly
       * out of vocabulary, and an unstable order there makes the cited passage look arbitrary.
       * eval/retrieval_parity.py pins this. */
      scored.sort(function (a, b) {
        return (b.score - a.score) || (a.i - b.i);
      });

      var out = [];
      for (var j = 0; j < Math.min(k || 3, scored.length); j++) {
        var pi = scored[j].i;
        out.push({ i: pi, score: scored[j].score, passage: passages[pi] });
      }
      return out;
    }

    return {
      search: search,
      size: N,
      scan: scan,
      /* exposed so grounded.js can ask "how rare is this term", which is what separates a
       * real question from a stopword coincidence */
      idfOf: idf,
      dfOf: function (t) { return dfOf[t]; },
      isStopword: function (t) { return !!STOP[t]; }
    };
  }

  return { build: build, scan: scan };
})();

if (typeof module !== 'undefined' && module.exports) { module.exports = PPW_RET; }
