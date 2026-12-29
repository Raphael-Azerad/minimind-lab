/* MiniMind forward pass in plain JS (UMD: browser global `MiniMindModel`, or require() in Node).
   Mirrors minimind/model.py forward(): token+pos embeddings, pre-LN blocks with causal
   multi-head attention and GELU MLP, final LN, output projection. Returns logits + attention. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.MiniMindModel = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  function decodeB64(b64) {
    var bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
    var bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  function loadWeights(ckpt) {
    var W = {};
    Object.keys(ckpt.weights).forEach(function (k) {
      var w = ckpt.weights[k];
      W[k] = { shape: w.shape, data: w.data || decodeB64(w.b64) };
    });
    return W;
  }

  function layerNorm(x, g, b) {
    var n = x.length, mu = 0, v = 0, i, out = new Float64Array(n);
    for (i = 0; i < n; i++) mu += x[i];
    mu /= n;
    for (i = 0; i < n; i++) v += (x[i] - mu) * (x[i] - mu);
    var r = 1 / Math.sqrt(v / n + 1e-5);
    for (i = 0; i < n; i++) out[i] = (x[i] - mu) * r * g[i] + b[i];
    return out;
  }

  // y = x @ W + b, W stored row-major (in, out)
  function linear(x, W, b) {
    var inD = W.shape[0], outD = W.shape[1], d = W.data, y = new Float64Array(outD), i, j;
    for (j = 0; j < outD; j++) y[j] = b ? b.data[j] : 0;
    for (i = 0; i < inD; i++) {
      var xi = x[i]; if (xi === 0) continue;
      var off = i * outD;
      for (j = 0; j < outD; j++) y[j] += xi * d[off + j];
    }
    return y;
  }

  function gelu(x) {
    var c = Math.sqrt(2 / Math.PI);
    return 0.5 * x * (1 + Math.tanh(c * (x + 0.044715 * x * x * x)));
  }

  function softmax(z) {
    var m = -Infinity, i, s = 0, out = new Float64Array(z.length);
    for (i = 0; i < z.length; i++) if (z[i] > m) m = z[i];
    for (i = 0; i < z.length; i++) { out[i] = Math.exp(z[i] - m); s += out[i]; }
    for (i = 0; i < z.length; i++) out[i] /= s;
    return out;
  }

  /* ids: array of token ids (length <= block_size). opts.causal (default true).
     Returns {logits: [T][V], attn: [L][H][T][T], shapes, hidden}. */
  function forward(W, cfg, ids, opts) {
    opts = opts || {};
    var causal = opts.causal !== false;
    var T = ids.length, D = cfg.d_model, H = cfg.n_head, hd = D / H, L = cfg.n_layer, V = cfg.vocab_size;
    var t, l, h, i, j, s;
    var x = [];
    for (t = 0; t < T; t++) {
      var row = new Float64Array(D);
      for (i = 0; i < D; i++) row[i] = W.tok_emb.data[ids[t] * D + i] + W.pos_emb.data[t * D + i];
      x.push(row);
    }
    var embeddings = x.map(function (r) { return Array.from(r); });
    var attnAll = [], attnOut = [], mlpHidden = [], blockOut = [];
    for (l = 0; l < L; l++) {
      var p = function (n) { return W["l" + l + "_" + n]; };
      var qkv = x.map(function (r) { return linear(layerNorm(r, p("ln1_g").data, p("ln1_b").data), p("Wqkv"), p("bqkv")); });
      var om = []; for (t = 0; t < T; t++) om.push(new Float64Array(D));
      var layerAttn = [];
      var scale = 1 / Math.sqrt(hd);
      for (h = 0; h < H; h++) {
        var A = [];
        for (i = 0; i < T; i++) {
          var sc = new Float64Array(T);
          for (j = 0; j < T; j++) {
            if (causal && j > i) { sc[j] = -1e9; continue; }
            s = 0;
            for (var d = 0; d < hd; d++) s += qkv[i][h * hd + d] * qkv[j][D + h * hd + d];
            sc[j] = s * scale;
          }
          var pr = softmax(sc);
          A.push(Array.from(pr));
          for (j = 0; j < T; j++) {
            if (pr[j] === 0) continue;
            for (var e = 0; e < hd; e++) om[i][h * hd + e] += pr[j] * qkv[j][2 * D + h * hd + e];
          }
        }
        layerAttn.push(A);
      }
      attnAll.push(layerAttn);
      attnOut.push(om.map(function (r) { return Array.from(r); }));
      var hid = [];
      for (t = 0; t < T; t++) {
        var a = linear(om[t], p("Wo"), p("bo"));
        for (i = 0; i < D; i++) x[t][i] += a[i];
        var u = linear(layerNorm(x[t], p("ln2_g").data, p("ln2_b").data), p("W1"), p("b1"));
        for (i = 0; i < u.length; i++) u[i] = gelu(u[i]);
        hid.push(Array.from(u.slice(0, 8)));
        var m = linear(u, p("W2"), p("b2"));
        for (i = 0; i < D; i++) x[t][i] += m[i];
      }
      mlpHidden.push(hid);
      blockOut.push(x.map(function (r) { return Array.from(r); }));
    }
    var logits = x.map(function (r) { return Array.from(linear(layerNorm(r, W.lnf_g.data, W.lnf_b.data), W.W_out, W.b_out)); });
    return {
      logits: logits, attn: attnAll, embeddings: embeddings,
      attnOut: attnOut, mlpHidden: mlpHidden, blockOut: blockOut, // per layer, for the architecture explorer
      shapes: { ids: [T], emb: [T, D], qkv: [T, 3 * D], attn: [H, T, T], mlpHidden: [T, cfg.mlp_mult * D], logits: [T, V] }
    };
  }

  // Simple seeded PRNG (mulberry32) so samples are reproducible in the browser.
  function rng(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /* Turn logits into a probability distribution with temperature (clamped to [0, 5]) and top-k.
     temperature <= 0.001 means greedy (one-hot on argmax). */
  function probsFrom(logits, temperature, topK) {
    var V = logits.length, i, temp = Math.min(5, Math.max(0, +temperature || 0));
    var out = new Float64Array(V);
    if (temp <= 1e-3) {
      var best = 0;
      for (i = 1; i < V; i++) if (logits[i] > logits[best]) best = i;
      out[best] = 1; return out;
    }
    var z = new Float64Array(V);
    for (i = 0; i < V; i++) z[i] = logits[i] / temp;
    if (topK > 0 && topK < V) {
      var sorted = Array.from(z).sort(function (a, b) { return b - a; });
      var cut = sorted[topK - 1];
      for (i = 0; i < V; i++) if (z[i] < cut) z[i] = -Infinity;
    }
    return softmax(z);
  }

  function sampleFrom(probs, rand) {
    var r = rand(), c = 0;
    for (var i = 0; i < probs.length; i++) { c += probs[i]; if (r < c) return i; }
    for (i = probs.length - 1; i >= 0; i--) if (probs[i] > 0) return i;
    return 0;
  }

  function makeTokenizer(itos) {
    var stoi = {};
    itos.forEach(function (c, i) { if (i > 0) stoi[c] = i; });
    return {
      itos: itos, vocabSize: itos.length,
      encode: function (s) { return Array.from(s).map(function (c) { return stoi[c] || 0; }); },
      decode: function (ids) { return ids.map(function (i) { return i > 0 && i < itos.length ? itos[i] : "?"; }).join(""); },
      unknown: function (s) { return Array.from(new Set(Array.from(s).filter(function (c) { return !stoi[c]; }))); }
    };
  }

  /* KV cache for incremental decoding. Each layer keeps the key and value vector of every position in
     the current window, so a new token costs one row of work instead of recomputing all T rows.
     Positional embeddings are absolute, so when the window slides (context > block_size) every cached
     key/value is stale (each token moved to a new position): we then recompute the window from scratch. */
  function KVCache(W, cfg) {
    this.W = W; this.cfg = cfg; this.ids = []; this.k = []; this.v = []; this.recomputes = 0;
    for (var l = 0; l < cfg.n_layer; l++) { this.k.push([]); this.v.push([]); }
  }
  KVCache.prototype.reset = function () {
    this.ids = []; for (var l = 0; l < this.cfg.n_layer; l++) { this.k[l] = []; this.v[l] = []; }
  };
  /* Append one token at the next position; returns its logits (Float64Array of size V). */
  KVCache.prototype.append = function (id) {
    var W = this.W, cfg = this.cfg, D = cfg.d_model, H = cfg.n_head, hd = D / H, pos = this.ids.length;
    if (pos >= cfg.block_size) throw new Error("KV cache full; slide the window by recomputing");
    var x = new Float64Array(D), i, j, h, e;
    for (i = 0; i < D; i++) x[i] = W.tok_emb.data[id * D + i] + W.pos_emb.data[pos * D + i];
    var scale = 1 / Math.sqrt(hd);
    for (var l = 0; l < cfg.n_layer; l++) {
      var p = function (n) { return W["l" + l + "_" + n]; };
      var qkv = linear(layerNorm(x, p("ln1_g").data, p("ln1_b").data), p("Wqkv"), p("bqkv"));
      this.k[l].push(qkv.slice(D, 2 * D)); this.v[l].push(qkv.slice(2 * D, 3 * D));
      var K = this.k[l], Vv = this.v[l], T = K.length, om = new Float64Array(D);
      for (h = 0; h < H; h++) {
        var sc = new Float64Array(T);
        for (j = 0; j < T; j++) {
          var s = 0;
          for (e = 0; e < hd; e++) s += qkv[h * hd + e] * K[j][h * hd + e];
          sc[j] = s * scale;
        }
        var pr = softmax(sc);
        for (j = 0; j < T; j++) for (e = 0; e < hd; e++) om[h * hd + e] += pr[j] * Vv[j][h * hd + e];
      }
      var a = linear(om, p("Wo"), p("bo"));
      for (i = 0; i < D; i++) x[i] += a[i];
      var u = linear(layerNorm(x, p("ln2_g").data, p("ln2_b").data), p("W1"), p("b1"));
      for (i = 0; i < u.length; i++) u[i] = gelu(u[i]);
      var m = linear(u, p("W2"), p("b2"));
      for (i = 0; i < D; i++) x[i] += m[i];
    }
    this.ids.push(id);
    return linear(layerNorm(x, W.lnf_g.data, W.lnf_b.data), W.W_out, W.b_out);
  };
  /* Logits for the last token of ctx (ctx.length <= block_size). Reuses the cache when ctx extends the
     cached ids by exactly one token; otherwise (new prompt, or the window slid) recomputes from scratch. */
  KVCache.prototype.logitsFor = function (ctx) {
    var n = this.ids.length, reuse = ctx.length === n + 1;
    for (var i = 0; reuse && i < n; i++) if (ctx[i] !== this.ids[i]) reuse = false;
    if (!reuse) { this.reset(); this.recomputes++; for (i = 0; i < ctx.length - 1; i++) this.append(ctx[i]); }
    return this.append(ctx[ctx.length - 1]);
  };

  /* Autoregressive generation. Returns {ids, steps:[{probs, chosen}]}. Uses the KV cache unless
     opts.cache === false. opts.keepLogits stores the raw logits used at each step (for tests). */
  function generate(W, cfg, ids, n, opts) {
    opts = opts || {};
    var rand = rng(opts.seed == null ? 0 : opts.seed), out = ids.length ? ids.slice() : [0], steps = [], logs = [];
    var cache = opts.cache === false ? null : new KVCache(W, cfg);
    n = Math.max(0, Math.min(500, n | 0));
    for (var k = 0; k < n; k++) {
      var ctx = out.slice(-cfg.block_size);
      var lg = cache ? cache.logitsFor(ctx) : forward(W, cfg, ctx).logits[ctx.length - 1];
      if (opts.keepLogits) logs.push(Array.from(lg));
      var pr = probsFrom(lg, opts.temperature == null ? 1 : opts.temperature, opts.topK || 0);
      var c = sampleFrom(pr, rand);
      if (opts.keepSteps) steps.push({ probs: Array.from(pr), chosen: c });
      out.push(c);
    }
    return { ids: out, steps: steps, logits: logs, recomputes: cache ? cache.recomputes : n };
  }

  /* Parameter count from hyperparameters alone (matches minimind/model.py init_params). */
  function paramCount(c) {
    var D = c.d_model, V = c.vocab_size, Tb = c.block_size, M = (c.mlp_mult || 4) * D;
    var perLayer = 2 * D + (D * 3 * D + 3 * D) + (D * D + D) + 2 * D + (D * M + M) + (M * D + D);
    return V * D + Tb * D + c.n_layer * perLayer + 2 * D + (D * V + V);
  }

  function bigramGenerate(probs, ids, n, opts) {
    opts = opts || {};
    var rand = rng(opts.seed || 0), out = ids.length ? ids.slice() : [0], steps = [];
    for (var k = 0; k < n; k++) {
      var row = probs[out[out.length - 1]];
      var pr = probsFrom(row.map(function (p) { return Math.log(p); }), opts.temperature == null ? 1 : opts.temperature, opts.topK || 0);
      var c = sampleFrom(pr, rand);
      if (opts.keepSteps) steps.push({ probs: Array.from(pr), chosen: c });
      out.push(c);
    }
    return { ids: out, steps: steps };
  }

  return { decodeB64: decodeB64, loadWeights: loadWeights, forward: forward, softmax: softmax, probsFrom: probsFrom,
           sampleFrom: sampleFrom, rng: rng, makeTokenizer: makeTokenizer, generate: generate, KVCache: KVCache, paramCount: paramCount, bigramGenerate: bigramGenerate };
});
