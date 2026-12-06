/* paperweight grounded answering: a retrieval-augmented generation pipeline,
 * compressed until it fits inside a PDF.
 *
 * RAG normally means five things: a chunker, an embedder, a vector index, a
 * retriever and a generator. This file is stages 4 and 5 only, because stages 1
 * to 3 happen at build time and their output gets printed into the document:
 *
 *   1. chunk      train/build_index.py, 420 passages of about 46 words
 *   2. embed      SKIPPED - see below
 *   3. index      BM25 term document frequencies, 2,322 terms
 *   4. retrieve   retriever.search(), top-k by score          <- here
 *   5. generate   engine.generateFromIds(), conditioned       <- here
 *
 * Why the embedder is missing and not merely small: a dense index needs a second
 * neural network, and the whole premise is that this document carries exactly one
 * set of weights. BM25 needs no weights at all, so "retrieve" is a few thousand
 * integer comparisons against a term frequency table that costs 148 KiB printed.
 * The cost is that BM25 matches words rather than meaning, which is why the
 * abstention logic below is more careful than you would need with vectors.
 *
 * Why grounding helps a model this small: it has no knowledge to fall back on, so
 * left alone it drifts. Handed a relevant passage, it only has to continue the
 * text in front of it, which is the one thing a 744K model can do well. The
 * retrieval is what supplies the content.
 *
 * The rules that matter:
 *   - if nothing scores, say so and do NOT generate. An ungrounded completion is
 *     the failure mode this whole module exists to avoid.
 *   - the citation is the passage the model was ACTUALLY conditioned on, not a
 *     best guess, because the two are the same variable by construction.
 *
 * ES5, no dependencies, runs inside the PDF and in the browser unchanged.
 */
var PPW_RAG = (function () {
  'use strict';

  /* Pipeline stage names, used by the API's per-stage latency histograms and by
   * the trace spans, so the metrics label the same stages this comment block
   * describes. */
  var STAGES = { RETRIEVE: 'rag.retrieve', GENERATE: 'rag.generate',
                 VERIFY: 'rag.verify' };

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

  /* Grounded continuations want a low temperature when the corpus is heterogeneous:
   * the passage supplies the content, so sampling wide only drifts. Measured at
   * 0.35 / 0.5 / 0.7 on three queries against the Gutenberg model: 0.35 stalled into
   * two-word fragments, 0.7 drifted to "why, then? the", 0.5 produced complete turns.
   *
   * That constant does NOT transfer to the TinyStories model, and carrying it over
   * unmeasured was a real defect: at 0.5 the tiny model produced
   * "i'm sorry, i'm sorry, i'm sorry" loops. Re-measured with eval/tune_temp.js at
   * 0.5 / 0.7 / 0.8 / 0.9 / 1.0: 1.0 looped on a 5-word cycle, and 0.9 gave the only
   * output that read as a story ("she was so excited to explore her garden ... but
   * suddenly, she heard a loud noise"). So the default is the measured one for the
   * model that ships, not a value inherited from a different vocabulary. */
  var DEFAULT_TEMP = 0.9;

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

    return { ask: ask, minScore: minScore, minIdf: minIdf, maxNew: maxNew,
             stages: STAGES };
  }

  return { build: build, stages: STAGES };
})();

/* Backwards-compatible alias. The PDF script and web/index.html both reference
 * PPW_ASK, and the rename is not worth a coordinated update across generated
 * files, so the old name stays bound to the same object. */
var PPW_ASK = PPW_RAG;

if (typeof module !== 'undefined' && module.exports) {
  module.exports = PPW_RAG;
  module.exports.PPW_ASK = PPW_RAG;
}
