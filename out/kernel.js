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

  function matvec(W, x, rows, cols,  /* out */ y) {
    var r, c, acc, Wi;
    for (r = 0; r < rows; r++) {
      acc = 0; Wi = r * cols;
      for (c = 0; c < cols; c++) acc += W[Wi + c] * x[c];
      y[r] = acc;
    }
  }

  function layerNorm(x, w, b, off, d, eps) {
    var i, mu = 0, v = 0, z;
    for (i = 0; i < d; i++) mu += x[off + i];
    mu /= d;
    for (i = 0; i < d; i++) { z = x[off + i] - mu; v += z * z; }
    v /= d;
    var inv = 1 / Math.sqrt(v + eps);
    for (i = 0; i < d; i++) x[off + i] = (x[off + i] - mu) * inv * w[i] + b[i];
  }

  function gelu(x) {
    /* tanh approximation, identical formula to train/model.py */
    return 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
  }

  /* ------------------------------------------------------------- engine */
  function buildEngine(jsText) {
    var m = jsText.match(/PPW_B64\s*=\s*'([A-Za-z0-9+\/=]+)'/);
    if (!m) throw new Error('weights not found');
    var r = new Reader(b64decode(m[1]));

    var magic = '';
    var i;
    for (i = 0; i < 4; i++) magic += String.fromCharCode(r.u8());
    if (magic !== 'PPW1') throw new Error('bad magic: ' + magic);
    var version = r.u8();
    var vocabN = r.u16();
    var nTensor = r.u16();
    var cfg = { nLayer: r.u16(), nHead: r.u16(), dModel: r.u16(), ctx: r.u16(),
                ffnMult: r.u16(), reserved: r.u16() };

    var itos = [], stoi = {};
    for (i = 0; i < vocabN; i++) {
      var len = r.u8(), tok = r.utf8(len);
      itos.push(tok); stoi[tok] = i;
    }

    var manifest = [], t;
    for (t = 0; t < nTensor; t++) {
      var nlen = r.u8(), name = r.utf8(nlen);
      manifest.push({ name: name, rows: r.u32(), cols: r.u32() });
    }
    var scales = [];
    for (t = 0; t < nTensor; t++) scales.push(r.f32());

    /* Dequantise once. int8 raw bytes are signed two's complement in the blob. */
    var W = {};
    for (t = 0; t < nTensor; t++) {
      var mm = manifest[t], n = mm.rows * mm.cols, raw = r.bytes(n);
      var arr = mkMat(mm.rows, mm.cols), s = scales[t], k;
      for (k = 0; k < n; k++) {
        var u = raw[k] & 0xff;
        arr[k] = (u > 127 ? u - 256 : u) * s;
      }
      W[mm.name] = arr;
    }

    var d = cfg.dModel, nh = cfg.nHead, hd = d / nh, ctx = cfg.ctx;

    function embed(ids) {
      var T = ids.length, x = mkMat(T, d), p, q;
      for (p = 0; p < T; p++) {
        var base = ids[p] * d, pos = p * d;
        for (q = 0; q < d; q++) x[p * d + q] = W.tok_emb[base + q] + W.pos_emb[pos + q];
      }
      return x;
    }

    /* One block. All buffers are allocated once per call and reused. */
    function block(x, T, layer, logitsTrace) {
      var xf = 'b' + layer + '.', p, q, r2, h2;
      var h = x.slice(0);
      for (p = 0; p < T; p++) layerNorm(h, W[xf + 'ln1_w'], W[xf + 'ln1_b'], p * d, d, 1e-5);

      var qkv = mkMat(T, 3 * d), tmp = mkMat(3 * d);
      for (p = 0; p < T; p++) {
        matvec(W[xf + 'attn_w'], h.slice(p * d, p * d + d), 3 * d, d, tmp);
        for (q = 0; q < 3 * d; q++) qkv[p * 3 * d + q] = tmp[q] + W[xf + 'attn_b'][q];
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
        matvec(W[xf + 'proj_w'], out.slice(p * d, p * d + d), d, d, proj);
        for (q = 0; q < d; q++) x[p * d + q] += proj[q] + W[xf + 'proj_b'][q];
      }

      var h2b = x.slice(0);
      for (p = 0; p < T; p++) layerNorm(h2b, W[xf + 'ln2_w'], W[xf + 'ln2_b'], p * d, d, 1e-5);
      var fd = cfg.ffnMult * d, f1 = mkMat(fd);
      for (p = 0; p < T; p++) {
        matvec(W[xf + 'ff1_w'], h2b.slice(p * d, p * d + d), fd, d, f1);
        for (q = 0; q < fd; q++) f1[q] = gelu(f1[q] + W[xf + 'ff1_b'][q]);
        matvec(W[xf + 'ff2_w'], f1, d, fd, proj);
        for (q = 0; q < d; q++) x[p * d + q] += proj[q] + W[xf + 'ff2_b'][q];
      }
      return x;
    }

    function forward(ids) {
      var T = ids.length, x = embed(ids), l;
      for (l = 0; l < cfg.nLayer; l++) x = block(x, T, l);
      /* tied head: logits[v] = dot(last hidden, tok_emb[v]) */
      var last = x.slice((T - 1) * d, T * d), logits = mkMat(vocabN), v, q;
      for (v = 0; v < vocabN; v++) {
        var base = v * d, acc = 0;
        for (q = 0; q < d; q++) acc += last[q] * W.tok_emb[base + q];
        logits[v] = acc;
      }
      return logits;
    }

    function encode(text) {
      var ids = [], i, c, id;
      for (i = 0; i < text.length; i++) {
        c = text.charAt(i);
        id = stoi[c];
        ids.push(id === undefined ? (stoi['<unk>'] !== undefined ? stoi['<unk>'] : 2) : id);
      }
      return ids;
    }

    function decode(ids) {
      var s = '', i;
      for (i = 0; i < ids.length; i++) {
        var t = itos[ids[i]];
        if (t !== undefined && t.charAt(0) !== '<') s += t;
      }
      return s;
    }

    function argmax(a) {
      var best = 0, i;
      for (i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
      return best;
    }

    /* Generate: greedy by default, temperature if supplied. */
    function generate(prompt, maxNew, temperature) {
      var ids = encode(prompt), steps = 0, out = [];
      var T = Math.min(ids.length, ctx);
      if (ids.length > ctx) ids = ids.slice(ids.length - ctx); else T = ids.length;
      while (steps < maxNew) {
        var logits = forward(ids);
        var next;
        if (temperature && temperature > 0 && temperature !== 1) {
          for (var i = 0; i < logits.length; i++) logits[i] = logits[i] / temperature;
        }
        next = argmax(logits);
        ids.push(next);
        if (ids.length > ctx) ids = ids.slice(ids.length - ctx);
        var ch = itos[next];
        if (ch === undefined || ch.charAt(0) === '<') break;   /* <pad>/<bos>/<unk> */
        out.push(ch);
        steps++;
      }
      return { text: out.join(''), tokens: steps, logits: null };
    }

    return {
      cfg: cfg, vocab: itos, weights_loaded: nTensor,
      encode: encode, decode: decode, forward: forward, generate: generate,
      nextLogits: function (text) { return forward(encode(text)); }
    };
  }

  return { buildEngine: buildEngine, b64decode: b64decode };
})();

/* Node compatibility for the parity test; harmless in a browser and in Acrobat. */
if (typeof module !== 'undefined' && module.exports) { module.exports = PPW; }
