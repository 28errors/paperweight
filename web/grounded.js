/* paperweight grounded answering: retrieve, condition, generate, cite.
 *
 * This is the piece that turns the PDF from "a model that writes Victorian prose"
 * into "a model that answers from a passage and tells you which one".
 *
 * Why grounding helps a model this small: it has no knowledge to fall back on, so
 * left alone it drifts. Handed a relevant passage, it only has to continue the
 * text in front of it, which is the one thing a 744K model can do well. The
 * retrieval is what supplies the content.
 *
 * The honesty rules that matter:
 *   - if nothing scores, say so and do NOT generate. An ungrounded completion is
 *     the failure mode this whole module exists to avoid.
 *   - the citation is the passage the model was ACTUALLY conditioned on, not a
 *     best guess, because the two are the same variable by construction.
 *
 * ES5, no dependencies, runs inside the PDF and in the browser unchanged.
 */
var PPW_ASK = (function () {
  'use strict';

  /* A passage is refused below this BM25 score. Chosen from the observed
   * distribution: a genuine two-term match lands above ~1.0, while a query whose
   * only overlap is a stopword sits around 0.4-0.5. Tuned on the queries in
   * eval/retrieval_parity.py, not guessed. */
  var MIN_SCORE = 0.75;
  /* Minimum IDF of the rarest query term that also appears in the winning
   * passage. IDF is log(1 + (N-d+0.5)/(d+0.5)), so for 420 passages this is about
   * "appears in fewer than ~30 passages". Stopwords sit near 0; a real name or
   * noun sits near 3. */
  var MIN_IDF = 1.6;
  /* Distinctive query words the winning passage must contain. Two, because one is
   * a coincidence: any document contains "won" somewhere. */
  var MIN_RARE = 2;

  /* Grounded continuations want a low temperature. The passage already supplies
   * the content, so sampling wide only makes the model drift away from what it
   * was given. Measured at 0.35 / 0.5 / 0.7 on three queries: 0.35 stalls into
   * two-word fragments, 0.7 drifts to "why, then? the", and 0.5 produces complete
   * turns of dialogue. */
  var DEFAULT_TEMP = 0.5;

  function build(engine, retriever, opts) {
    var o = opts || {};
    var minScore = (o.minScore === undefined) ? MIN_SCORE : o.minScore;
    var minIdf = (o.minIdf === undefined) ? MIN_IDF : o.minIdf;
    var minRare = (o.minRare === undefined) ? MIN_RARE : o.minRare;
    var maxNew = o.maxNew || 40;
    var temp = (o.temperature === undefined) ? DEFAULT_TEMP : o.temperature;
    var topK = o.topK || 8;

    /* Abstention needs a signal that distinguishes "the document talks about this"
     * from "the question shares words with the document".
     *
     * Tried and rejected, in order:
     *   1. a raw BM25 floor          - "what is the capital of france" scores 4.6
     *                                   on stopwords alone
     *   2. max IDF of a matched term - "explain quantum entanglement" has
     *                                   explain:4.54, which looks strong but is one
     *                                   word of three and names nothing present
     *   3. IDF coverage ratio        - bad queries score 1.00 because their single
     *                                   known term is the one that matched
     *
     * What works is counting how many RARE query terms the passage actually
     * contains. Measured over 9 labelled queries: real questions score 2 to 5,
     * questions about France, taxes, physics or football score 0 or 1. Requires
     * at least two, because one rare word is a coincidence.
     *
     * Known limitation, measured not hidden: "who won the 2018 world cup" scores 2
     * ("won", "world") and is wrongly answered. Rare-word counting cannot tell a
     * question about a year from a question about a novel. Fixing that needs
     * real entailment, which a 744K model cannot do.
     */
    function rareHits(query, passage) {
      var terms = retriever.scan(String(query || '').toLowerCase());
      var low = passage.toLowerCase(), n = 0;
      var seen = {};
      for (var i = 0; i < terms.length; i++) {
        var t = terms[i];
        if (t.length < 3 || seen[t]) continue;
        seen[t] = 1;
        if (retriever.idfOf(t) < MIN_IDF) continue;       // common word, no evidence
        if (low.indexOf(t) !== -1) n++;
      }
      return n;
    }

    function ask(query) {
      var hits = retriever.search(query, 3);
      if (!hits.length) {
        return { answered: false, citation: null, answer: '',
                 candidates: 0, reason: 'no passage in the document matched the question' };
      }
      var best = hits[0];
      var rare = rareHits(query.toLowerCase(), best.passage.text);

      // Two gates: a passage must score at all, and must contain at least two of
      // the query's rare words. One rare word is a coincidence; zero means the
      // match was entirely stopwords.
      if (best.score < minScore || rare < minRare) {
        return { answered: false, citation: null, answer: '',
                 candidates: hits.length,
                 reason: 'the document contains no passage about this' +
                         ' (' + rare + ' distinctive term' +
                         (rare === 1 ? '' : 's') + ' matched)' };
      }

      /* Condition on the passage, then let the model continue it. The passage is
         truncated to leave room for the completion inside the 256-token window. */
      var passageText = best.passage.text;
      var words = passageText.split(' ');
      var room = engine.cfg.ctx - maxNew - 4;
      if (words.length > room) passageText = words.slice(words.length - room).join(' ');

      var ids = engine.encode(passageText);
      var gen = engine.generateFromIds(ids, maxNew, temp, topK);

      return {
        answered: true,
        citation: {
          book: best.passage.book,
          para: best.passage.para,
          text: best.passage.text,
          score: Math.round(best.score * 100) / 100
        },
        answer: gen.text,
        tokens: gen.tokens,
        candidates: hits.length,
        reason: ''
      };
    }

    return { ask: ask, minScore: minScore, minIdf: minIdf, maxNew: maxNew };
  }

  return { build: build };
})();

if (typeof module !== 'undefined' && module.exports) { module.exports = PPW_ASK; }
