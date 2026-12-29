/* MiniMind Lab UI. Classic script: reads window.MINIMIND (exported run) and MiniMindModel (forward pass). */
(function () {
  "use strict";
  var R = window.MINIMIND, M = window.MiniMindModel;
  var $ = function (id) { return document.getElementById(id); };
  if (!R || !M) { $("nodata").hidden = false; return; }
  var cfg = R.config, tok = M.makeTokenizer(R.vocab), V = cfg.vocab_size;
  var weights = {};
  function W(name) { return weights[name] || (weights[name] = M.loadWeights(R.checkpoints[name])); }
  var ckptNames = Object.keys(R.checkpoints);
  var chrono = ckptNames.filter(function (n) { return n !== "best"; }); // checkpoints in training order
  var mainCkpt = R.checkpoints.best ? "best" : ckptNames[ckptNames.length - 1];
  var reduceMotion = typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var narrow = typeof window.matchMedia === "function" && window.matchMedia("(max-width: 600px)").matches;
  var esc = function (s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); };
  var show = function (c) { return c === "\n" ? "\u21b5" : c === " " ? "\u2423" : c; };
  var fmt = function (x, d) { return Number(x).toLocaleString(undefined, { maximumFractionDigits: d == null ? 0 : d, minimumFractionDigits: d || 0 }); };
  function stat(v, l) { return '<div class="stat"><b>' + v + "</b><span>" + l + "</span></div>"; }
  function bars(el, rows, max, hit) {
    el.innerHTML = rows.map(function (r) {
      return '<div class="bar' + (r[0] === hit ? " hit" : "") + '"><span>' + esc(r[0]) + '</span><i style="width:' + (100 * r[1] / max).toFixed(1) + '%"></i><span class="t">' + r[2] + "</span></div>";
    }).join("");
  }

  // 1. Corpus
  var cs = R.corpusStats;
  $("corpus-stats").innerHTML = stat(fmt(cs.chars), "characters") + stat(fmt(cs.tokens), "tokens (1 per char)") + stat(cs.vocab_size, "vocab size (incl. &lt;unk&gt;)") +
    stat(fmt(cs.train_tokens), "train tokens") + stat(fmt(cs.val_tokens), "held-out val tokens (" + esc(cs.split || "split") + ")") + stat(fmt(cs.bytes / 1024, 1) + " KB", "UTF-8 size");
  bars($("top-tokens"), cs.top_tokens.slice(0, 15).map(function (t) { return [show(t[0]), t[1], (100 * t[1] / cs.chars).toFixed(1) + "%"]; }), cs.top_tokens[0][1]);
  $("examples").innerHTML = cs.examples.map(function (e) { return '<pre class="ex">' + esc(e) + "</pre>"; }).join("");
  $("source").textContent = "Source: " + cs.source;
  $("limits").textContent = "Limitations: " + cs.limitations;

  // 2. Tokenizer
  function renderTok() {
    var s = $("tok-in").value, ids = tok.encode(s), unk = tok.unknown(s);
    $("tok-out").innerHTML = Array.from(s).map(function (c, i) {
      return '<span class="tk' + (ids[i] === 0 ? " unk" : "") + (i < ids.length - cfg.block_size ? " out" : "") + '" title="id ' + ids[i] + '">' + esc(show(c)) + "<small>" + ids[i] + "</small></span>";
    }).join("");
    $("tok-meta").innerHTML = "ids: [" + ids.join(", ") + "]<br>decoded: " + esc(JSON.stringify(tok.decode(ids))) +
      "<br>length " + ids.length + " · unknown chars: " + (unk.length ? esc(unk.join(" ")) + " → id 0 (&lt;unk&gt;, decodes as ?)" : "none") +
      "<br>context window: " + cfg.block_size + " tokens" + (ids.length > cfg.block_size ? " — the model only sees the last " + cfg.block_size + " (faded tokens are cut off)" : "");
  }
  $("tok-in").addEventListener("input", renderTok); renderTok();

  // 3. Architecture
  var archPrompt = "The sky is";
  $("arch-prompt").textContent = JSON.stringify(archPrompt);
  var archIds = tok.encode(archPrompt), T = archIds.length, D = cfg.d_model, H = cfg.n_head;
  var archRes = M.forward(W(mainCkpt), cfg, archIds);
  var lastProbs = M.softmax(archRes.logits[T - 1]);
  var top = Array.from(lastProbs).map(function (p, i) { return [i, p]; }).sort(function (a, b) { return b[1] - a[1]; });
  var pg = cfg.param_groups || {};
  function mat(rows, n) { return rows.slice(0, 3).map(function (r) { return "[" + Array.from(r).slice(0, n || 6).map(function (v) { return (v >= 0 ? " " : "") + v.toFixed(3); }).join(" ") + " …]"; }).join("\n") + "\n…"; }
  var stages = [
    ["Input", "text", "[" + T + " chars]", "The raw prompt string.", "Everything starts as plain characters.", "", JSON.stringify(archPrompt)],
    ["Token IDs", "[" + T + " chars]", "[" + T + "]", "Look up each character in the vocabulary (unknown → 0).", "Turns text into integers the model can index with.", "0", "[" + archIds.join(", ") + "]"],
    ["Embeddings (+pos)", "[" + T + "]", "[" + T + " × " + D + "]", "x_t = E_tok[id_t] + E_pos[t]", "Each token becomes a learned " + D + "-dim vector; position embeddings tell the model where it is.", pg.embeddings, mat(archRes.embeddings)],
    ["Attention ×" + cfg.n_layer, "[" + T + " × " + D + "]", "[" + T + " × " + D + "]", "LN → Q,K,V = xW (" + H + " heads × " + (D / H) + " dims) → softmax(QKᵀ/√d + causal mask) V → Wₒ, added to the residual", "Lets each position gather information from earlier positions. Attention weights per layer: [" + H + " heads × " + T + " × " + T + "].", pg.attention, "layer 0, head 0, attention row of the last position (sums to 1):\n" + archRes.attn[0][0][T - 1].map(function (v) { return v.toFixed(3); }).join(" ") +
      "\n\nlayer 0 attention output (heads concatenated, before Wₒ), first 3 positions:\n" + mat(archRes.attnOut[0])],
    ["MLP ×" + cfg.n_layer, "[" + T + " × " + D + "]", "[" + T + " × " + D + "]", "LN → x W₁ [" + D + "→" + cfg.mlp_mult * D + "] → GELU → W₂ [" + cfg.mlp_mult * D + "→" + D + "], added to the residual", "Per-position computation that transforms what attention gathered.", pg.mlp, "layer 0 hidden after GELU (first 8 of " + cfg.mlp_mult * D + "), first 3 positions:\n" + mat(archRes.mlpHidden[0], 8) +
      "\n\nresidual stream after the last block [" + T + " × " + D + "]:\n" + mat(archRes.blockOut[cfg.n_layer - 1])],
    ["Logits", "[" + T + " × " + D + "]", "[" + T + " × " + V + "]", "final LN, then z = h W_out + b", "One score per vocabulary entry, at every position.", pg.output + (pg.layernorm ? " (+" + pg.layernorm + " LayerNorm)" : ""), mat([archRes.logits[T - 1]], 8)],
    ["Softmax", "[" + V + "]", "[" + V + "]", "p_i = exp(z_i) / Σ exp(z_j)", "Converts scores at the last position into probabilities that sum to 1.", "0", top.slice(0, 5).map(function (t) { return JSON.stringify(tok.itos[t[0]]) + " " + (100 * t[1]).toFixed(1) + "%"; }).join("\n")],
    ["Next token", "[" + V + "]", "1 id", "sample (or argmax) from p", "Append it and repeat — that is generation.", "0", "argmax → " + JSON.stringify(tok.itos[top[0][0]])]
  ];
  var pipe = $("pipeline");
  stages.forEach(function (s, i) {
    if (i) pipe.insertAdjacentHTML("beforeend", '<span class="arr" aria-hidden="true">→</span>');
    var b = document.createElement("button"); b.setAttribute("role", "tab"); b.textContent = s[0];
    b.addEventListener("click", function () { selectStage(i); }); pipe.appendChild(b);
  });
  function selectStage(i) {
    var s = stages[i];
    Array.from(pipe.querySelectorAll("button")).forEach(function (b, j) { b.setAttribute("aria-selected", String(i === j)); });
    $("stage-detail").innerHTML = "<dl><dt>Input shape</dt><dd class='shape'>" + s[1] + "</dd><dt>Output shape</dt><dd class='shape'>" + s[2] +
      "</dd><dt>Operation</dt><dd class='math'>" + esc(s[3]) + "</dd><dt>Purpose</dt><dd>" + esc(s[4]) + "</dd><dt>Parameters</dt><dd class='mono'>" + (s[5] === "" ? "—" : fmt(s[5]) === "NaN" ? s[5] : fmt(s[5])) +
      "</dd></dl>" + (s[6] ? '<div class="matrix">' + esc(s[6]) + "</div>" : "");
  }
  selectStage(3);
  $("param-table").innerHTML = "<table><caption class='note'>Parameter count by component</caption><tr><th>component</th><th>params</th><th>share</th></tr>" +
    Object.keys(pg).map(function (k) { return "<tr><td>" + k + "</td><td>" + fmt(pg[k]) + "</td><td>" + (100 * pg[k] / cfg.param_count).toFixed(1) + "%</td></tr>"; }).join("") +
    "<tr><th>total</th><th>" + fmt(cfg.param_count) + "</th><th></th></tr></table>";

  // 3b. Parameter calculator (pure formula, M.paramCount; equals cfg.param_count at the trained settings)
  var pcIds = { d: "d_model", l: "n_layer", h: "n_head", t: "block_size", v: "vocab_size" };
  Object.keys(pcIds).forEach(function (k) { $("pc-" + k).value = cfg[pcIds[k]]; $("pc-" + k).addEventListener("input", renderPC); });
  function renderPC() {
    var c = { mlp_mult: cfg.mlp_mult };
    Object.keys(pcIds).forEach(function (k) { c[pcIds[k]] = Math.max(1, parseInt($("pc-" + k).value, 10) || 1); });
    var n = M.paramCount(c), ok = c.d_model % c.n_head === 0;
    var emb = c.vocab_size * c.d_model + c.block_size * c.d_model, M4 = c.mlp_mult * c.d_model;
    $("pc-out").innerHTML = "total <b>" + fmt(n) + "</b> parameters" + (n === cfg.param_count ? " (= the trained model)" : " (" + (n / cfg.param_count).toFixed(2) + "× the trained model)") +
      "<br>embeddings " + fmt(emb) + " · per block " + fmt(4 * c.d_model + 4 * c.d_model * c.d_model + 4 * c.d_model + 2 * c.d_model * M4 + M4 + c.d_model) + " × " + c.n_layer +
      " · output " + fmt(c.d_model * c.vocab_size + c.vocab_size) + " · float32 size " + fmt(n * 4 / 1024, 0) + " KB" +
      (ok ? "<br>head dim " + c.d_model / c.n_head + " (heads do not change the count: they split d_model)" : "<br><b>d_model must be divisible by heads</b>");
  }
  renderPC();

  // 4. Training
  var mets = R.metrics, last = mets[mets.length - 1], B = R.baseline;
  var bestM = mets.reduce(function (a, m) { return m.val_loss < a.val_loss ? m : a; }, mets[0]);
  $("train-stats").innerHTML = stat(last.step, "steps") + stat(fmt(last.elapsed, 1) + " s", "wall time") + stat(fmt(last.tokens), "tokens processed") +
    stat(bestM.val_loss.toFixed(3), "best val loss (step " + bestM.step + ")") + stat(last.val_loss.toFixed(3), "final val loss") + stat(B.bigram_val_loss.toFixed(3), "bigram val loss") +
    stat(cfg.lr, "peak lr (cosine)") + stat(R.device, "device");
  (function chart() {
    var svg = $("loss-chart"), w = 900, h = 340, l = 50, r = 150, t = 14, b = 34;
    var maxS = last.step, maxL = Math.max(B.uniform_loss, mets[0].val_loss) * 1.05;
    var X = function (s) { return l + (w - l - r) * s / maxS; }, Y = function (v) { return t + (h - t - b) * (1 - v / maxL); };
    var g = "";
    for (var v = 0; v <= maxL; v += 0.5) g += '<line x1="' + l + '" x2="' + (w - r) + '" y1="' + Y(v) + '" y2="' + Y(v) + '" stroke="#eee"/><text x="' + (l - 6) + '" y="' + (Y(v) + 4) + '" text-anchor="end">' + v.toFixed(1) + "</text>";
    for (var s = 0; s <= maxS; s += Math.ceil(maxS / 8 / 100) * 100) g += '<text x="' + X(s) + '" y="' + (h - 12) + '" text-anchor="middle">' + s + "</text>";
    g += '<text x="' + ((l + w - r) / 2) + '" y="' + (h - 0) + '" text-anchor="middle">step</text>';
    function line(key, color) { return '<polyline fill="none" stroke="' + color + '" stroke-width="2" points="' + mets.map(function (m) { return X(m.step) + "," + Y(m[key]); }).join(" ") + '"/>'; }
    function hline(v, color, label) { return '<line x1="' + l + '" x2="' + (w - r) + '" y1="' + Y(v) + '" y2="' + Y(v) + '" stroke="' + color + '" stroke-dasharray="5 4"/><text x="' + (w - r + 6) + '" y="' + (Y(v) + 4) + '" style="fill:' + color + '">' + label + " " + v.toFixed(2) + "</text>"; }
    g += hline(B.uniform_loss, "#888", "uniform ln V") + hline(B.bigram_val_loss, "#b5650d", "bigram val") + line("train_loss", "#1f5fd1") + line("val_loss", "#14825a");
    g += '<text x="' + (w - r + 6) + '" y="' + (Y(last.train_loss) - 6) + '" style="fill:#1f5fd1">train ' + last.train_loss.toFixed(3) + '</text><text x="' + (w - r + 6) + '" y="' + (Y(last.val_loss) + 12) + '" style="fill:#14825a">val ' + last.val_loss.toFixed(3) + "</text>";
    svg.innerHTML = g;
  })();

  // 5. Generation
  ["g-ckpt", "a-ckpt"].forEach(function (id) {
    var sel = $(id);
    ckptNames.forEach(function (n) { sel.add(new Option(n + " (step " + R.checkpoints[n].step + ")", n)); });
    if (id === "g-ckpt") sel.add(new Option("bigram baseline", "bigram"));
    sel.value = mainCkpt;
  });
  function runGen(prompt, n, temp, topK, seed, which) {
    var ids = tok.encode(prompt), opts = { temperature: temp, topK: topK, seed: seed, keepSteps: true };
    return which === "bigram" ? M.bigramGenerate(B.probs, ids, n, opts) : M.generate(W(which), cfg, ids, n, opts);
  }
  var lastGen = null;
  function genParams() {
    var t = parseFloat($("g-temp").value); if (!isFinite(t)) t = 1; t = Math.min(5, Math.max(0, t)); $("g-temp").value = t;
    var n = Math.min(400, Math.max(1, parseInt($("g-len").value, 10) || 1)); $("g-len").value = n;
    return { prompt: $("g-prompt").value, n: n, t: t, k: Math.max(0, parseInt($("g-topk").value, 10) || 0), seed: parseInt($("g-seed").value, 10) || 0, which: $("g-ckpt").value };
  }
  function busy(on) { $("g-run").disabled = $("g-multi").disabled = on; }
  $("g-run").addEventListener("click", function () {
    var p = genParams(); busy(true); $("g-out").textContent = "generating…";
    setTimeout(function () {
      var r = runGen(p.prompt, p.n, p.t, p.k, p.seed, p.which);
      lastGen = { res: r, start: tok.encode(p.prompt).length || 1 };
      $("g-step").max = r.steps.length - 1; $("g-step").value = 0; $("g-step-wrap").hidden = false;
      renderStep(); busy(false);
    }, 10);
  });
  function renderStep() {
    if (!lastGen) return;
    var k = +$("g-step").value, r = lastGen.res, st = r.steps[k], s0 = lastGen.start;
    $("g-step-val").textContent = k + " (choosing char " + (s0 + k + 1) + ")";
    var text = r.ids.map(function (id, i) { var c = esc(tok.itos[id] === "<unk>" ? "?" : tok.itos[id]); return i < s0 ? '<span class="p">' + c + "</span>" : i === s0 + k ? '<span class="cur">' + c + "</span>" : c; }).join("");
    $("g-out").innerHTML = text;
    var rows = st.probs.map(function (p, i) { return [i, p]; }).sort(function (a, b) { return b[1] - a[1]; }).slice(0, 10);
    bars($("g-probs"), rows.map(function (x) { return [show(tok.itos[x[0]]), x[1], (100 * x[1]).toFixed(1) + "%"]; }), rows[0][1] || 1, show(tok.itos[st.chosen]));
  }
  $("g-step").addEventListener("input", renderStep);
  $("g-multi").addEventListener("click", function () {
    var p = genParams(); busy(true); $("g-multi-out").innerHTML = "<p class='note'>generating 4 samples…</p>";
    setTimeout(function () {
      $("g-multi-out").innerHTML = [0, 0.5, 1, 1.5].map(function (t) {
        var r = runGen(p.prompt, p.n, t, p.k, p.seed, p.which);
        return '<div class="card"><h4>T = ' + t + (t === 0 ? " (greedy)" : "") + '</h4><pre class="sample">' + esc(tok.decode(r.ids)) + "</pre></div>";
      }).join(""); busy(false);
    }, 10);
  });

  // 6. Checkpoint comparison
  $("cmp").innerHTML = ckptNames.map(function (n) {
    var c = R.checkpoints[n], m = mets.filter(function (x) { return x.step <= c.step; }).pop();
    return '<div class="card"><h4>' + n + " · step " + c.step + (m ? " · val " + m.val_loss.toFixed(3) : "") + "</h4>" +
      c.samples.map(function (s) { return '<pre class="sample">' + esc(s.text) + "</pre>"; }).join("") + "</div>";
  }).join("") + '<div class="card"><h4>bigram baseline · val ' + B.bigram_val_loss.toFixed(3) + '</h4><pre class="sample">' + esc(B.bigram_sample) + "</pre></div>";

  // 7. Attention
  for (var i = 0; i < cfg.n_layer; i++) $("a-layer").add(new Option("layer " + i, i));
  for (i = 0; i < cfg.n_head; i++) $("a-head").add(new Option("head " + i, i));
  var sel = { q: -1, k: -1 };
  function renderAttn() {
    var ids = tok.encode($("a-prompt").value).slice(-Math.min(cfg.block_size, narrow ? 24 : 40));
    if (!ids.length) { $("a-heat").innerHTML = ""; return; }
    var unmask = $("a-unmask").checked;
    var res = M.forward(W($("a-ckpt").value), cfg, ids, { causal: !unmask });
    var A = res.attn[+$("a-layer").value][+$("a-head").value], n = ids.length, heat = $("a-heat");
    if (sel.q >= n) sel.q = n - 1;
    if (sel.q < 0) sel.q = n - 1;
    heat.style.gridTemplateColumns = "var(--cell) repeat(" + n + ", var(--cell))";
    var h = '<span class="lbl"></span>' + ids.map(function (id) { return '<span class="lbl">' + esc(show(tok.itos[id])) + "</span>"; }).join("");
    for (var q = 0; q < n; q++) {
      h += '<span class="lbl">' + esc(show(tok.itos[ids[q]])) + "</span>";
      for (var k = 0; k < n; k++) {
        var v = A[q][k], future = k > q;
        var col = future && unmask ? "rgba(181,101,13," + (0.15 + 0.85 * v) + ")" : "rgba(31,95,209," + (0.04 + 0.96 * Math.sqrt(v)) + ")";
        h += '<button class="c' + (q === sel.q && k === sel.k ? " sel" : "") + '" data-q="' + q + '" data-k="' + k + '" style="background:' + col + '" aria-label="query ' + q + " " + show(tok.itos[ids[q]]) + " attends to key " + k + " " + show(tok.itos[ids[k]]) + ": " + (100 * v).toFixed(1) + '%"></button>';
      }
    }
    heat.innerHTML = h;
    var row = A[sel.q].map(function (v, k) { return [k, v]; }).sort(function (a, b) { return b[1] - a[1]; }).slice(0, 6);
    $("a-focus").innerHTML = "<b>Query position " + sel.q + " (" + esc(JSON.stringify(tok.itos[ids[sel.q]])) + ")</b> reads most from:<div class='bars'>" +
      row.map(function (r) { return '<div class="bar"><span>' + r[0] + ":" + esc(show(tok.itos[ids[r[0]]])) + '</span><i style="width:' + (100 * r[1]).toFixed(1) + '%"></i><span class="t">' + (100 * r[1]).toFixed(1) + "%</span></div>"; }).join("") + "</div>";
    $("a-note").textContent = unmask
      ? "ILLUSTRATIVE: the causal mask has been removed, so orange cells show what each position would read from the future. The model was never trained this way — these values are not what it computes during generation."
      : "Real causal attention from the trained weights. Rows = query (the position predicting next), columns = keys. The upper triangle is zero because the mask forbids looking ahead. Click a cell to inspect its row.";
  }
  $("a-heat").addEventListener("click", function (e) { var b = e.target.closest("button"); if (!b) return; sel.q = +b.dataset.q; sel.k = +b.dataset.k; renderAttn(); });
  ["a-prompt", "a-layer", "a-head", "a-ckpt", "a-unmask"].forEach(function (id) { $(id).addEventListener(id === "a-prompt" ? "input" : "change", function () { if (id === "a-prompt") sel.q = -1; renderAttn(); }); });
  renderAttn();

  // 0. Watch it learn: replay of the recorded checkpoints
  (function hero() {
    var HP = "The sky is ", GP = "The river ", cache = {}, idx = 0, timer = null;
    var slider = $("h-slider");
    slider.max = chrono.length - 1;
    $("h-prompt").textContent = JSON.stringify(HP);
    var maxS = last.step, w = 520, h = 260, l = 40, r = 12, t = 10, b = 28;
    var maxL = Math.max(B.uniform_loss, mets[0].val_loss) * 1.05;
    var X = function (s) { return l + (w - l - r) * s / maxS; }, Y = function (v) { return t + (h - t - b) * (1 - v / maxL); };
    var base = "";
    for (var v = 0; v <= maxL; v += 1) base += '<line x1="' + l + '" x2="' + (w - r) + '" y1="' + Y(v) + '" y2="' + Y(v) + '" stroke="#eee"/><text x="' + (l - 6) + '" y="' + (Y(v) + 4) + '" text-anchor="end">' + v.toFixed(0) + "</text>";
    base += '<line x1="' + l + '" x2="' + (w - r) + '" y1="' + Y(B.bigram_val_loss) + '" y2="' + Y(B.bigram_val_loss) + '" stroke="#b5650d" stroke-dasharray="5 4"/><text x="' + (w - r) + '" y="' + (Y(B.bigram_val_loss) - 5) + '" text-anchor="end" style="fill:#b5650d">bigram val ' + B.bigram_val_loss.toFixed(2) + "</text>";
    ["train_loss", "val_loss"].forEach(function (k, i) {
      base += '<polyline fill="none" stroke="' + (i ? "#14825a" : "#1f5fd1") + '" stroke-width="2" points="' + mets.map(function (m) { return X(m.step) + "," + Y(m[k]); }).join(" ") + '"/>';
    });
    base += '<text x="' + ((l + w - r) / 2) + '" y="' + (h - 4) + '" text-anchor="middle">training step</text>';
    function frame(name) {
      if (cache[name]) return cache[name];
      var Wc = W(name), c = R.checkpoints[name];
      var g = M.generate(Wc, cfg, tok.encode(GP), 140, { temperature: 0.8, seed: 1 });
      var fw = M.forward(Wc, cfg, tok.encode(HP)), pr = M.softmax(fw.logits[fw.logits.length - 1]);
      var top = Array.from(pr).map(function (p, i) { return [i, p]; }).sort(function (a, b) { return b[1] - a[1]; }).slice(0, 8);
      var m = mets.filter(function (x) { return x.step <= c.step; }).pop() || mets[0];
      return (cache[name] = { step: c.step, text: tok.decode(g.ids), top: top, m: m });
    }
    function render() {
      var name = chrono[idx], f = frame(name);
      slider.value = idx;
      $("h-label").textContent = (idx + 1) + " / " + chrono.length + " · step " + f.step + " · train " + f.m.train_loss.toFixed(3) + " · val " + f.m.val_loss.toFixed(3);
      $("h-chart").innerHTML = base + '<line x1="' + X(f.step) + '" x2="' + X(f.step) + '" y1="' + t + '" y2="' + (h - b) + '" stroke="#1b1d22" stroke-dasharray="2 3"/>' +
        '<circle cx="' + X(f.m.step) + '" cy="' + Y(f.m.train_loss) + '" r="5" fill="#1f5fd1"/><circle cx="' + X(f.m.step) + '" cy="' + Y(f.m.val_loss) + '" r="5" fill="#14825a"/>' +
        '<text x="' + Math.min(X(f.step) + 6, w - 90) + '" y="' + (t + 12) + '" style="fill:#1b1d22">step ' + f.step + "</text>";
      $("h-src").textContent = "live: generated in your browser from this checkpoint's weights";
      $("h-sample").innerHTML = '<span class="p">' + esc(GP) + "</span>" + esc(f.text.slice(GP.length));
      bars($("h-probs"), f.top.map(function (x) { return [show(tok.itos[x[0]]), x[1], (100 * x[1]).toFixed(1) + "%"]; }), 1);
    }
    function stop() { if (timer) clearInterval(timer); timer = null; $("h-play").innerHTML = "&#9654; Play"; $("h-play").setAttribute("aria-pressed", "false"); }
    $("h-play").addEventListener("click", function () {
      if (timer) return stop();
      if (idx >= chrono.length - 1) idx = 0;
      $("h-play").innerHTML = "&#10074;&#10074; Pause"; $("h-play").setAttribute("aria-pressed", "true");
      render();
      timer = setInterval(function () { if (idx >= chrono.length - 1) return stop(); idx++; render(); }, reduceMotion ? 2600 : 1500);
    });
    slider.addEventListener("input", function () { stop(); idx = +slider.value; render(); });
    render();
  })();

  // 8. Gradient descent toy (MiniGD): SGD vs Adam on a 2-parameter surface
  (function gdToy() {
    var G = window.MiniGD; if (!G) return;
    var S = G.SURFACES, surfSel = $("gd-surf"), start = null, anim = null, N = 400;
    Object.keys(S).forEach(function (k) { surfSel.add(new Option(S[k].label, k)); });
    function lr() { return Math.pow(10, +$("gd-lr").value); }
    function surf() { return S[surfSel.value]; }
    function px(x, y) { var rg = surf().range; return [(x - rg[0]) / (rg[1] - rg[0]) * N, (1 - (y - rg[2]) / (rg[3] - rg[2])) * N]; }
    function field() {
      var sf = surf(), rg = sf.range, n = 40, cell = N / n, out = "", lo = Infinity, hi = -Infinity, vals = [];
      for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) {
        var v = Math.log(1e-3 + sf.f(rg[0] + (j + 0.5) / n * (rg[1] - rg[0]), rg[3] - (i + 0.5) / n * (rg[3] - rg[2])));
        vals.push(v); lo = Math.min(lo, v); hi = Math.max(hi, v);
      }
      vals.forEach(function (v, k) {
        var a = 1 - (v - lo) / (hi - lo);
        out += '<rect x="' + (k % n) * cell + '" y="' + Math.floor(k / n) * cell + '" width="' + (cell + 0.5) + '" height="' + (cell + 0.5) + '" fill="rgba(27,29,34,' + (0.05 + 0.6 * a * a).toFixed(3) + ')"/>';
      });
      var m = px(sf.min[0], sf.min[1]);
      return out + '<text x="' + (m[0] + 6) + '" y="' + (m[1] - 6) + '" style="fill:#fff">min</text><circle cx="' + m[0] + '" cy="' + m[1] + '" r="3" fill="#fff"/>';
    }
    function pathSvg(path, color, k) {
      var pts = path.slice(0, k + 1).map(function (p) { var q = px(p.x, p.y); return Math.max(-50, Math.min(N + 50, q[0])).toFixed(1) + "," + Math.max(-50, Math.min(N + 50, q[1])).toFixed(1); });
      var e = pts[pts.length - 1].split(",");
      return '<polyline fill="none" stroke="' + color + '" stroke-width="2" points="' + pts.join(" ") + '"/><circle cx="' + e[0] + '" cy="' + e[1] + '" r="4" fill="' + color + '"/>';
    }
    function draw() {
      if (anim) clearInterval(anim);
      $("gd-lr-val").textContent = lr().toPrecision(2);
      var sf = surf(); if (!start) start = surfSel.value === "bowl" ? [-2.5, 2] : [-1.5, 2.5];
      var n = Math.min(500, Math.max(1, parseInt($("gd-n").value, 10) || 1));
      var a = G.run(sf, G.sgd(lr()), start, n), b = G.run(sf, G.adam(lr()), start, n), bg = field(), k = reduceMotion ? n : 0;
      function paint() {
        var ka = Math.min(k, a.length - 1), kb = Math.min(k, b.length - 1);
        $("gd-plot").innerHTML = bg + pathSvg(a, "#1f5fd1", ka) + pathSvg(b, "#b5650d", kb) + '<circle cx="' + px(start[0], start[1])[0] + '" cy="' + px(start[0], start[1])[1] + '" r="5" fill="none" stroke="#fff" stroke-width="2"/>';
        var fl = function (p) { return isFinite(p.loss) && p.loss < 1e9 ? p.loss.toPrecision(3) : "diverged"; };
        $("gd-out").innerHTML = "start (" + start[0].toFixed(2) + ", " + start[1].toFixed(2) + ") · loss " + sf.f(start[0], start[1]).toPrecision(3) + " · lr " + lr().toPrecision(2) +
          "<br><span class='c-sgd'>SGD</span> step " + ka + ": loss " + fl(a[ka]) + (a.length - 1 < n ? " (stopped: diverged)" : "") +
          "<br><span class='c-adam'>Adam</span> step " + kb + ": loss " + fl(b[kb]);
      }
      paint();
      if (k < n) anim = setInterval(function () { k += Math.max(1, Math.round(n / 60)); if (k >= n) { k = n; clearInterval(anim); anim = null; } paint(); }, 30);
    }
    $("gd-plot").addEventListener("click", function (e) {
      var box = this.getBoundingClientRect(), rg = surf().range;
      var fx = (e.clientX - box.left) / box.width, fy = (e.clientY - box.top) / box.height;
      start = [rg[0] + fx * (rg[1] - rg[0]), rg[3] - fy * (rg[3] - rg[2])];
      draw();
    });
    surfSel.addEventListener("change", function () { start = null; draw(); });
    ["gd-lr", "gd-n"].forEach(function (id) { $(id).addEventListener("input", draw); });
    $("gd-replay").addEventListener("click", draw);
    draw();
  })();
})();
