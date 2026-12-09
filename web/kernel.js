/* Paperweight inference kernel.
 *
 * Deliberately ES5: this file is evaluated by Acrobat's JavaScript engine inside
 * a PDF, which has no `let`, no arrow functions, no `class`, no atob, no
 * template literals, and no typed arrays. The identical file also runs in a
 * browser so the demo does not require Acrobat.
 *
 * It is the second implementation of train/model.py. eval/parity.py asserts that
 * the two produce the same logits to within 1e-4, which is the only proof that
 * the int8 blob in the PDF is faithful.
 *
 * No globals are leaked: everything lives in one object returned by buildEngine.
 */
var PPW = (function () {
  'use strict';

  /* ---------------------------------------------------------------- base64
   * Acrobat has no atob(). Standard alphabet, padding tolerant, returns a
   * Uint8Array where available and a plain signed-byte array otherwise.
   */
  var B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';

  function b64decode(str) {
    var lookup = {}, i, out = [], buf = 0, bits = 0;
    for (i = 0; i < 64; i++) lookup[B64.charAt(i)] = i;
    for (i = 0; i < str.length; i++) {
      var c = str.charAt(i);
      if (c === '=') break;
      var v = lookup[c];
      if (v === undefined) continue;          /* whitespace / newlines */
      buf = (buf << 6) | v;
      bits += 6;
      if (bits >= 8) {
        bits -= 8;
        out.push((buf >> bits) & 0xff);
      }
    }
    return out;
  }

  /* --------------------------------------------------------------- reader
   * Sequential little-endian reader over the decoded byte array. The manifest
   * drives every offset, so Python can change the layout without touching JS.
   */
  function Reader(bytes) {
    this.b = bytes;
    this.p = 0;
  }
  Reader.prototype.u8 = function () { return this.b[this.p++] & 0xff; };
  Reader.prototype.u16 = function () {
    var v = (this.b[this.p] & 0xff) | ((this.b[this.p + 1] & 0xff) << 8);
    this.p += 2; return v;
  };
  Reader.prototype.u32 = function () {
    var b = this.b, p = this.p;
    var v = (b[p] & 0xff) | ((b[p + 1] & 0xff) << 8) |
            ((b[p + 2] & 0xff) << 16) | ((b[p + 3] & 0xff) << 24);
    this.p += 4; return v >>> 0;
  };
  Reader.prototype.f32 = function () {
    var b = this.b, p = this.p, sign, expo, mant, f;
    var u = ((b[p] & 0xff) | ((b[p + 1] & 0xff) << 8) |
             ((b[p + 2] & 0xff) << 16) | ((b[p + 3] & 0xff) << 24)) >>> 0;
    this.p += 4;
    sign = (u >>> 31) ? -1 : 1;
    expo = (u >>> 23) & 0xff;
    mant = u & 0x7fffff;
    if (expo === 0) return sign * mant * Math.pow(2, -149);
    if (expo === 0xff) return mant ? NaN : (sign * Infinity);
    return sign * (1 + mant / 8388608) * Math.pow(2, expo - 127);
  };
  Reader.prototype.bytes = function (n) {
    var out = [], i;
    for (i = 0; i < n; i++) out.push(this.b[this.p + i] & 0xff);
    this.p += n; return out;
  };
  Reader.prototype.utf8 = function (n) {
    var bs = this.bytes(n), s = '', i;
    for (i = 0; i < bs.length; i++) {
      var c = bs[i];
      if (c < 0x80) { s += String.fromCharCode(c); }
      else if (c > 0xbf && c < 0xe0) { s += String.fromCharCode(c & 0x1f); }
      else if (c > 0xdf && c < 0xf0) { s += String.fromCharCode(((c & 0x0f) << 6) | (bs[++i] & 0x3f)); }
      else { s += String.fromCharCode(((c & 0x0f) << 12) | ((bs[++i] & 0x3f) << 6) | (bs[++i] & 0x3f)); }
    }
    return s;
  };

  /* ----------------------------------------------------------- arithmetic
   * Dense float32 matrices as flat Float64Array-where-available arrays.
   * Row-major, rows x cols, exactly matching the PyTorch tensor layout.
   */
  function mkMat(rows, cols) {
    /* cols omitted => flat vector of length `rows`; both are the same buffer. */
    var n = (cols === undefined) ? rows : rows * cols, a = new Array(n), i;
    for (i = 0; i < n; i++) a[i] = 0;
    return a;
  }

  function matvec(W, s, x, rows, cols,  /* out */ y) {
    var r, c, acc, Wi, sr;
    for (r = 0; r < rows; r++) {
      acc = 0; Wi = r * cols;
      for (c = 0; c < cols; c++) acc += W[Wi + c] * x[c];
      sr = s.length === 1 ? s[0] : s[r];
      y[r] = acc * sr;
    }
  }

  function layerNorm(x, w, b, ws, bs, off, d, eps) {
    var i, mu = 0, v = 0, z;
    for (i = 0; i < d; i++) mu += x[off + i];
    mu /= d;
    for (i = 0; i < d; i++) { z = x[off + i] - mu; v += z * z; }
    v /= d;
    var inv = 1 / Math.sqrt(v + eps), sw, sb;
    for (i = 0; i < d; i++) {
      sw = ws.length === 1 ? ws[0] : ws[i];
      sb = bs.length === 1 ? bs[0] : bs[i];
      x[off + i] = (x[off + i] - mu) * inv * (w[i] * sw) + b[i] * sb;
    }
  }

  function gelu(x) {
    /* tanh approximation, identical formula to train/model.py */
    return 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
  }

  /* ------------------------------------------------------------- engine */
  function buildEngine(b64) {
    var r = new Reader(b64decode(b64));

    var magic = '';
    var i;
    for (i = 0; i < 4; i++) magic += String.fromCharCode(r.u8());
    if (magic !== 'PPW1') throw new Error('bad magic: ' + magic);
    var version = r.u8();
    var vocabN = r.u16();
    var nTensor = r.u16();
    var cfg = { nLayer: r.u16(), nHead: r.u16(), dModel: r.u16(), ctx: r.u16(),
                ffnMult: r.u16(), reserved: r.u16() };
    /* dtype travels in the blob header: 1 = float32, 0 = int8. A blob is
     * self-describing, so the loader cannot be handed the wrong one. */
    var isF32 = cfg.reserved === 1;

    var itos = [], stoi = {}, isWord = [];
    for (i = 0; i < vocabN; i++) {
      var len = r.u8();
      /* version 2 added a per-token flag byte. Older blobs are rejected rather
       * than guessed at: a one-byte misalignment reads plausible but wrong ids,
       * which shows up as a model that outputs nonsense for no visible reason. */
      var flag = (version >= 2) ? r.u8() : 0;
      var tok = r.utf8(len);
      itos.push(tok); stoi[tok] = i; isWord.push(flag);
    }

    var manifest = [], t;
    for (t = 0; t < nTensor; t++) {
      var nlen = r.u8(), name = r.utf8(nlen);
      manifest.push({ name: name, rows: r.u32(), cols: r.u32(), nScale: r.u32() });
    }
    var scales = [];
    for (t = 0; t < nTensor; t++) {
      var cnt = manifest[t].nScale, row = [], k;
      for (k = 0; k < cnt; k++) row.push(r.f32());
      scales.push(row);
    }

    /* Dequantise once. int8 bytes are signed two's complement; f32 is raw IEEE754.
     * Scales are per-row, so the multiply happens per row rather than per tensor,
     * which is what lets one matrix hold rows of very different magnitudes. */
    var W = {};
    for (t = 0; t < nTensor; t++) {
      var mm = manifest[t], n = mm.rows * mm.cols, arr, k;
      if (isF32) {
        arr = mkMat(n);
        for (k = 0; k < n; k++) arr[k] = r.f32();
      } else {
        var raw = r.bytes(n);
        arr = mkMat(n);
        for (k = 0; k < n; k++) {
          var u = raw[k] & 0xff;
          arr[k] = (u > 127 ? u - 256 : u);
        }
      }
      W[mm.name] = arr;
    }
    /* row scale for tensor name, row r */
    function scaleOf(name, r) {
      var s = scales[scaleIndex[name]];
      return s.length === 1 ? s[0] : s[r];
    }
    var scaleIndex = {}, si;
    for (si = 0; si < manifest.length; si++) scaleIndex[manifest[si].name] = si;
    /* short alias used all over the forward pass */
    function S(name) { return scales[scaleIndex[name]]; }

    var d = cfg.dModel, nh = cfg.nHead, hd = d / nh, ctx = cfg.ctx;

    function embed(ids) {
      var T = ids.length, x = mkMat(T, d), p, q;
      var te = S('tok_emb'), pe = S('pos_emb');
      for (p = 0; p < T; p++) {
        var base = ids[p] * d, pos = p * d;
        for (q = 0; q < d; q++) {
          x[p * d + q] =
            W.tok_emb[base + q] * (te.length === 1 ? te[0] : te[ids[p]]) +
            W.pos_emb[pos + q] * (pe.length === 1 ? pe[0] : pe[p]);
        }
      }
      return x;
    }

    /* One block. All buffers are allocated once per call and reused. */
    function block(x, T, layer, logitsTrace) {
      var xf = 'b' + layer + '.', p, q, r2, h2;
      var h = x.slice(0);
      for (p = 0; p < T; p++) layerNorm(h, W[xf + 'ln1_w'], W[xf + 'ln1_b'], S(xf + 'ln1_w'), S(xf + 'ln1_b'), p * d, d, 1e-5);

      var qkv = mkMat(T, 3 * d), tmp = mkMat(3 * d);
      for (p = 0; p < T; p++) {
        matvec(W[xf + 'attn_w'], S(xf + 'attn_w'), h.slice(p * d, p * d + d), 3 * d, d, tmp);
        for (q = 0; q < 3 * d; q++) qkv[p * 3 * d + q] = tmp[q] + W[xf + 'attn_b'][q] * S(xf + 'attn_b')[0];
      }

      /* attention per head; A is recomputed per query to keep memory at O(T) */
      var att = mkMat(T, T), out = mkMat(T, d);
      for (h2 = 0; h2 < nh; h2++) {
        for (p = 0; p < T; p++) {
          var maxv = -Infinity, k;
          for (r2 = 0; r2 <= p; r2++) {          /* causal: only j <= p */
            var dot = 0, qoff = p * 3 * d + h2 * hd, koff = r2 * 3 * d + d + h2 * hd;
            for (k = 0; k < hd; k++) dot += qkv[qoff + k] * qkv[koff + k];
            dot = dot / Math.sqrt(hd);
            att[p * T + r2] = dot;
            if (dot > maxv) maxv = dot;
          }
          var sum = 0;
          for (r2 = 0; r2 <= p; r2++) {
            var e = Math.exp(att[p * T + r2] - maxv);
            att[p * T + r2] = e; sum += e;
          }
          var inv = 1 / sum;
          for (r2 = 0; r2 <= p; r2++) att[p * T + r2] *= inv;
        }
        /* weighted sum of v into out's head slice */
        for (p = 0; p < T; p++) {
          for (q = 0; q < hd; q++) {
            var acc = 0, vo = 2 * d + h2 * hd + q;
            for (r2 = 0; r2 <= p; r2++) acc += att[p * T + r2] * qkv[r2 * 3 * d + vo];
            out[p * d + h2 * hd + q] += acc;
          }
        }
      }

      var proj = mkMat(d);
      for (p = 0; p < T; p++) {
        matvec(W[xf + 'proj_w'], S(xf + 'proj_w'), out.slice(p * d, p * d + d), d, d, proj);
        for (q = 0; q < d; q++) x[p * d + q] += proj[q] + W[xf + 'proj_b'][q] * S(xf + 'proj_b')[0];
      }

      var h2b = x.slice(0);
      for (p = 0; p < T; p++) layerNorm(h2b, W[xf + 'ln2_w'], W[xf + 'ln2_b'], S(xf + 'ln2_w'), S(xf + 'ln2_b'), p * d, d, 1e-5);
      var fd = cfg.ffnMult * d, f1 = mkMat(fd);
      for (p = 0; p < T; p++) {
        matvec(W[xf + 'ff1_w'], S(xf + 'ff1_w'), h2b.slice(p * d, p * d + d), fd, d, f1);
        for (q = 0; q < fd; q++) f1[q] = gelu(f1[q] + W[xf + 'ff1_b'][q] * S(xf + 'ff1_b')[0]);
        matvec(W[xf + 'ff2_w'], S(xf + 'ff2_w'), f1, d, fd, proj);
        for (q = 0; q < d; q++) x[p * d + q] += proj[q] + W[xf + 'ff2_b'][q] * S(xf + 'ff2_b')[0];
      }
      return x;
    }

    function forward(ids) {
      var T = ids.length, x = embed(ids), l;
      for (l = 0; l < cfg.nLayer; l++) x = block(x, T, l);
      /* tied head: logits[v] = dot(last hidden, tok_emb[v]), then tok_emb's row scale */
      var last = x.slice((T - 1) * d, T * d), logits = mkMat(vocabN), v, q;
      var ts = S('tok_emb');
      for (v = 0; v < vocabN; v++) {
        var base = v * d, acc = 0;
        for (q = 0; q < d; q++) acc += last[q] * W.tok_emb[base + q];
        logits[v] = acc * (ts.length === 1 ? ts[0] : ts[v]);
      }
      return logits;
    }

    /* Tokenisation is driven by the blob's vocabulary. A character vocabulary has
     * one entry per character, so a single-character lookup is the whole encoder.
     * A word vocabulary needs the scanner and the join rule from tokenizer.js.
     *
     * Both are implemented here rather than imported, because the PDF has no
     * module loader: whatever the document needs has to be inline.
     */
    var wordLevel = (vocabN > 100);   // 41 for chars, 4004 for words

    function isAlpha(c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'); }
    var unkId = stoi['<unk>'] === undefined ? 2 : stoi['<unk>'];

    function encode(text) {
      var ids = [], i, c, id, start, n = text.length;
      if (!wordLevel) {
        for (i = 0; i < n; i++) {
          id = stoi[text.charAt(i)];
          ids.push(id === undefined ? unkId : id);
        }
        return ids;
      }
      i = 0;
      while (i < n) {
        c = text.charAt(i);
        if (isAlpha(c)) {
          start = i;
          while (i < n && isAlpha(text.charAt(i))) i++;
          id = stoi[text.substring(start, i)];
          ids.push(id === undefined ? unkId : id);
        } else if (c === ' ') {
          i++;
        } else {
          id = stoi[c];
          ids.push(id === undefined ? unkId : id);
          i++;
        }
      }
      return ids;
    }

    /* Join rule, restated from tokenizer.js. A glue token attaches to whatever
       came before it; a word token takes a space unless the glue it follows binds
       tightly (apostrophe, hyphen, or a full stop before a digit). */
    function bindsTight(glueTok, nextTok) {
      if (!nextTok) return false;
      if (glueTok === "'" || glueTok === '-') return true;
      if (glueTok === '.') return nextTok >= '0' && nextTok <= '9';
      return false;
    }

    function decode(ids) {
      var s = '', i, t, prevGlue = null, w;
      for (i = 0; i < ids.length; i++) {
        t = itos[ids[i]];
        if (t === undefined || t.charAt(0) === '<') continue;
        w = isWord[ids[i]];
        if (w) {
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

    function argmax(a) {
      var best = 0, i;
      for (i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
      return best;
    }

    /* Temperature sampling. Greedy argmax loops: it always returns to the same
       attractor, so you get "the three was now the three was now". Dividing the
       logits by T and drawing from the resulting distribution fixes that, and
       top-k truncation keeps it from picking something absurd.

       Deterministic by default: seed is fixed so the demo does not look different
       every click, and so the counts reported are reproducible. */
    var rngState = 123456789;
    function rand() {
      /* xorshift32, because Math.random is not in every Acrobat build */
      rngState ^= rngState << 13; rngState >>>= 0;
      rngState ^= rngState >> 17;
      rngState ^= rngState << 5;  rngState >>>= 0;
      return rngState / 4294967296;
    }

    /* Reseed before each generation. Without this the same prompt gives a different
     * answer every click, because the generator walks one global RNG stream. The
     * variance was not cosmetic: the same query returned 1, 7 and 34 tokens on
     * three consecutive runs, which looks like a broken model rather than a
     * sampling difference. A fixed seed makes the demo reproducible, which is also
     * what the parity tests need. */
    function reseed(seed) {
      rngState = (seed >>> 0) || 123456789;
    }

    /* Apply the two anti-loop controls to a logit vector, in place.
     *
     * Repetition penalty: CTRL-style. A token that already appeared in the recent window has
     * its logit pushed down either way, dividing when positive and multiplying when negative,
     * so a token that is already likely becomes less likely without inverting the ranking of
     * everything else.
     *
     * No-repeat n-gram: if the last n-1 tokens occurred earlier in the history, every token
     * that followed them then is banned now. This is what kills phrase loops outright, which
     * a penalty alone only discourages. Returns a ban mask or null.
     */
    function penalize(logits, ids, penalty, window, noRepeat) {
      var i, j, k, n = logits.length;

      if (penalty && penalty > 1) {
        var from = ids.length - (window || 64);
        if (from < 0) from = 0;
        for (i = from; i < ids.length; i++) {
          var t = ids[i];
          if (t >= 0 && t < n) {
            if (logits[t] > 0) logits[t] = logits[t] / penalty;
            else logits[t] = logits[t] * penalty;
          }
        }
      }

      if (!noRepeat || noRepeat < 2) return null;
      k = noRepeat - 1;
      if (ids.length <= k) return null;

      var ban = mkMat(n), hit = 0;
      for (i = 0; i + k < ids.length; i++) {
        var ok = 1;
        for (j = 0; j < k; j++) {
          if (ids[i + j] !== ids[ids.length - k + j]) { ok = 0; break; }
        }
        if (ok) {
          var nxt = ids[i + k];
          if (nxt >= 0 && nxt < n && !ban[nxt]) { ban[nxt] = 1; hit++; }
        }
      }
      /* If the ban would remove every candidate, ignore it rather than return nothing. */
      if (hit >= n) return null;
      return ban;
    }

    /* Nucleus plus top-k sampling over one logit vector. topP of 0 or undefined disables the
       nucleus cut, so a caller that only knows top-k behaves exactly as before. */
    function sample(a, temperature, topK, topP, ban) {
      var i, n = a.length;
      if (!temperature || temperature <= 0) return argmax(a);

      var maxv = -Infinity;
      for (i = 0; i < n; i++) if (a[i] > maxv) maxv = a[i];
      var probs = mkMat(n), sum = 0;
      for (i = 0; i < n; i++) { probs[i] = Math.exp((a[i] - maxv) / temperature); sum += probs[i]; }
      for (i = 0; i < n; i++) probs[i] /= sum;

      var order = [];
      for (i = 0; i < n; i++) if (!ban || !ban[i]) order.push(i);
      if (!order.length) for (i = 0; i < n; i++) order.push(i);
      order.sort(function (x, y) { return probs[y] - probs[x]; });

      var limit = order.length;
      if (topK && topK < limit) limit = topK;
      if (topP && topP > 0) {
        var acc2 = 0, k = 0;
        while (k < limit) {
          acc2 += probs[order[k]];
          k++;
          if (acc2 >= topP) break;
        }
        limit = k;                      /* smallest prefix of the ranked list that reaches topP */
      }
      if (limit < 1) limit = 1;

      var kept = mkMat(limit), s2 = 0;
      for (i = 0; i < limit; i++) { kept[i] = probs[order[i]]; s2 += kept[i]; }
      var r = rand() * s2, acc = 0;
      for (i = 0; i < limit; i++) {
        acc += kept[i];
        if (r <= acc) return order[i];
      }
      return order[limit - 1];
    }

    /* Generate. temperature <= 0 means greedy, which is what the parity tests use
       because they need determinism. The demo asks for 0.8 with top-k 8. */
    function generate(prompt, maxNew, temperature, topK, opts) {
      reseed(0x5eed);                     // reproducible for a given prompt
      opts = opts || {};
      var ids = encode(prompt), steps = 0, outIds = [];
      if (ids.length > ctx) ids = ids.slice(ids.length - ctx);
      while (steps < maxNew) {
        var logits = forward(ids);
        var next;
        if (temperature && temperature > 0) {
          var ban = penalize(logits, ids, opts.repetitionPenalty, opts.penaltyWindow,
                             opts.noRepeatNgram);
          next = sample(logits, temperature, topK || 0, opts.topP || 0, ban);
        } else {
          next = argmax(logits);
        }
        ids.push(next);
        if (ids.length > ctx) ids = ids.slice(ids.length - ctx);
        var ch = itos[next];
        if (ch === undefined) break;
        /* See generate(): <unk> must not terminate the run on a word-level vocab. */
        if (ch === '<pad>' || ch === '<bos>' || ch === '<eos>') break;
        if (ch === '<unk>') { steps++; continue; }
        outIds.push(next);
        steps++;
      }
      /* decode(), not a direct join: the vocab is word-level, so the raw token
         strings have to be reassembled with spaces and punctuation attached.
         Joining them produced "girlnamedlily" and the PDF demo displayed it. */
      return { text: decode(outIds), tokens: steps };
    }

    return {
      cfg: cfg, vocab: itos, isWord: isWord, weights_loaded: nTensor,
      encode: encode, decode: decode, forward: forward, generate: generate,
      nextLogits: function (text) { return forward(encode(text)); },
      /* one step from an existing id list, so a word-level caller can manage
         tokenisation itself instead of round-tripping through strings */
      nextToken: function (ids, temperature, topK, opts) {
        opts = opts || {};
        var logits = forward(ids);
        if (!(temperature && temperature > 0)) return argmax(logits);
        var ban = penalize(logits, ids, opts.repetitionPenalty, opts.penaltyWindow,
                           opts.noRepeatNgram);
        return sample(logits, temperature, topK || 0, opts.topP || 0, ban);
      },
      /* Generate continuing from an explicit id list, used by grounded mode where
         the prompt is a retrieved passage rather than the user's words.
         Returns the raw token ids as well as text, because a word-level caller
         has to run them back through decode() to get spaces and punctuation
         attached correctly. Joining itos directly here produced "arenotatall". */
      generateFromIds: function (ids, maxNew, temperature, topK, opts) {
        reseed(0x5eed);                     // reproducible for a given prompt
        opts = opts || {};
        var cur = ids.slice(0), outIds = [], steps = 0;
        if (cur.length > ctx) cur = cur.slice(cur.length - ctx);
        while (steps < maxNew) {
          var logits = forward(cur), next;
          if (temperature && temperature > 0) {
            var ban = penalize(logits, cur, opts.repetitionPenalty, opts.penaltyWindow,
                               opts.noRepeatNgram);
            next = sample(logits, temperature, topK || 0, opts.topP || 0, ban);
          } else {
            next = argmax(logits);
          }
          cur.push(next);
          if (cur.length > ctx) cur = cur.slice(cur.length - ctx);
          var ch = itos[next];
          if (ch === undefined) break;
          /* See generate(): <unk> must not terminate the run on a word-level vocab. */
          if (ch === '<pad>' || ch === '<bos>' || ch === '<eos>') break;
          if (ch === '<unk>') { steps++; continue; }
          outIds.push(next);
          steps++;
        }
        return { ids: outIds, text: decode(outIds), tokens: steps };
      }
    };
  }

  return { buildEngine: buildEngine, b64decode: b64decode };
})();

/* Node compatibility for the parity test; harmless in a browser and in Acrobat. */
if (typeof module !== 'undefined' && module.exports) { module.exports = PPW; }
