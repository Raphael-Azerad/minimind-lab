// node --test tests/  — checks the browser forward pass against Python, plus tokenizer and sampling.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const M = require("../app/js/model.js");

const ctx = { window: {} };
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../app/data/run.js"), "utf8"), ctx);
const R = JSON.parse(JSON.stringify(ctx.window.MINIMIND)); // normalize cross-realm objects
const cfg = R.config;
const W = M.loadWeights(R.checkpoints.final);
const tok = M.makeTokenizer(R.vocab);

test("export has expected structure", () => {
  const names = Object.keys(R.checkpoints);
  assert.strictEqual(names[0], "init");
  assert.deepStrictEqual(names.slice(-2), ["final", "best"]);
  assert.ok(R.checkpoints.best.step <= R.checkpoints.final.step);
  assert.ok(names.length >= 6, "expected >= 6 checkpoints, got " + names.length);
  const steps = names.slice(0, -1).map((n) => R.checkpoints[n].step);
  steps.forEach((s, i) => { if (i) assert.ok(s > steps[i - 1], "checkpoint steps increase"); });
  names.forEach((n) => assert.ok(R.checkpoints[n].samples.length > 0, n + " has recorded samples"));
  assert.strictEqual(R.vocab.length, cfg.vocab_size);
  assert.ok(R.metrics.length > 5);
  assert.strictEqual(W.tok_emb.data.length, cfg.vocab_size * cfg.d_model);
});

test("JS forward logits match Python logits (fixture)", () => {
  const fx = R.fixture;
  assert.deepStrictEqual(tok.encode(fx.text), fx.ids);
  const out = M.forward(W, cfg, fx.ids);
  let worst = 0;
  fx.logits.forEach((row, t) => row.forEach((v, i) => { worst = Math.max(worst, Math.abs(v - out.logits[t][i])); }));
  assert.ok(worst < 1e-3, "max abs diff " + worst);
});

test("causal attention rows sum to 1 and ignore the future", () => {
  const ids = tok.encode("We found ice");
  const a = M.forward(W, cfg, ids);
  a.attn.forEach((layer) => layer.forEach((head) => head.forEach((row, q) => {
    assert.ok(Math.abs(row.reduce((s, v) => s + v, 0) - 1) < 1e-9);
    row.forEach((v, k) => { if (k > q) assert.ok(v < 1e-12); });
  })));
  const ids2 = ids.slice(); ids2[8] = (ids2[8] + 1) % cfg.vocab_size;
  const b = M.forward(W, cfg, ids2);
  for (let t = 0; t < 8; t++) b.logits[t].forEach((v, i) => assert.ok(Math.abs(v - a.logits[t][i]) < 1e-9));
});

test("tokenizer round trip and unknown chars", () => {
  assert.strictEqual(tok.decode(tok.encode("MISSION LOG")), "MISSION LOG");
  assert.deepStrictEqual(tok.encode("Ü"), [0]);
  assert.strictEqual(tok.decode([0]), "?");
  assert.deepStrictEqual(tok.unknown("aÜb€"), ["Ü", "€"]);
});

test("sampling: temperature extremes, top-k, length, seed", () => {
  const logits = [1, 3, 2];
  assert.deepStrictEqual(Array.from(M.probsFrom(logits, 0)), [0, 1, 0]);
  assert.deepStrictEqual(Array.from(M.probsFrom(logits, -3)), [0, 1, 0]);
  const hot = M.probsFrom(logits, 1e9);
  assert.ok(Math.abs(hot.reduce((s, v) => s + v, 0) - 1) < 1e-12 && hot.every(Number.isFinite));
  const k1 = M.probsFrom(logits, 1, 1);
  assert.strictEqual(k1[1], 1);
  const g1 = M.generate(W, cfg, tok.encode("We "), 20, { temperature: 0.8, seed: 3 });
  const g2 = M.generate(W, cfg, tok.encode("We "), 20, { temperature: 0.8, seed: 3 });
  assert.strictEqual(g1.ids.length, 23);
  assert.deepStrictEqual(g1.ids, g2.ids);
  const long = M.generate(W, cfg, tok.encode("x".repeat(70)), 2, { temperature: 0 });
  assert.strictEqual(long.ids.length, 72);
  const bg = M.bigramGenerate(R.baseline.probs, tok.encode("M"), 5, { seed: 1 });
  assert.strictEqual(bg.ids.length, 6);
});

const GD = require("../app/js/gd.js");

test("KV cache logits equal full recompute within 1e-5 over a 100-token generation (window slides)", () => {
  const prompt = tok.encode("The river ");
  const a = M.generate(W, cfg, prompt, 100, { temperature: 0.9, seed: 3, keepLogits: true });
  const b = M.generate(W, cfg, prompt, 100, { temperature: 0.9, seed: 3, keepLogits: true, cache: false });
  assert.deepStrictEqual(a.ids, b.ids);
  assert.strictEqual(a.logits.length, 100);
  let worst = 0;
  a.logits.forEach((row, t) => row.forEach((v, i) => { worst = Math.max(worst, Math.abs(v - b.logits[t][i])); }));
  assert.ok(worst < 1e-5, "max abs diff " + worst);
  // 10 + 100 tokens > block_size 64: the window slid, so the cache must have recomputed after the first fill.
  assert.ok(prompt.length + 100 > cfg.block_size);
  assert.ok(a.recomputes > 1, "expected recomputes after sliding, got " + a.recomputes);
});

test("KV cache incremental append matches forward() at every position", () => {
  const ids = tok.encode("A model learns spelling first.");
  const full = M.forward(W, cfg, ids).logits;
  const kv = new M.KVCache(W, cfg);
  ids.forEach((id, t) => {
    const lg = kv.append(id);
    lg.forEach((v, i) => assert.ok(Math.abs(v - full[t][i]) < 1e-9));
  });
  assert.throws(() => { const k2 = new M.KVCache(W, cfg); for (let i = 0; i <= cfg.block_size; i++) k2.append(1); });
});

test("paramCount formula matches the real exported model and per-layer arithmetic", () => {
  assert.strictEqual(M.paramCount(cfg), cfg.param_count);
  let real = 0;
  Object.values(W).forEach((w) => { real += w.data.length; });
  assert.strictEqual(M.paramCount(cfg), real);
  const base = { vocab_size: 69, d_model: 64, n_layer: 2, n_head: 4, block_size: 64, mlp_mult: 4 };
  assert.strictEqual(M.paramCount(base), 113093); // v0.1.0 model size (vocab 69), the count reported for the 0.1.0 run
  assert.strictEqual(M.paramCount(Object.assign({}, base, { n_layer: 3 })) - M.paramCount(base), 49984);
});

test("gradient toy: analytic gradients match finite differences", () => {
  Object.values(GD.SURFACES).forEach((S) => {
    [[0.3, -1.2], [-1.5, 2.0], [1.1, 0.7]].forEach(([x, y]) => {
      const g = S.grad(x, y), h = 1e-6;
      const nx = (S.f(x + h, y) - S.f(x - h, y)) / (2 * h), ny = (S.f(x, y + h) - S.f(x, y - h)) / (2 * h);
      assert.ok(Math.abs(g[0] - nx) < 1e-4 && Math.abs(g[1] - ny) < 1e-4);
    });
  });
});

test("gradient toy: SGD and Adam steps are correct and converge", () => {
  const S = GD.SURFACES.bowl;
  // SGD: p - lr * g. From (2, 1) with lr 0.1: g = (2, 10) -> (1.8, 0).
  const p1 = GD.sgd(0.1).step([2, 1], S.grad(2, 1));
  assert.ok(Math.abs(p1[0] - 1.8) < 1e-12 && Math.abs(p1[1] - 0) < 1e-12);
  // Adam first step moves each coordinate by ~lr * sign(g), whatever the gradient size.
  const a1 = GD.adam(0.1).step([2, 1], S.grad(2, 1));
  assert.ok(Math.abs(a1[0] - 1.9) < 1e-6 && Math.abs(a1[1] - 0.9) < 1e-6);
  // SGD with lr above 2/10 diverges on the steep axis; Adam with the same lr does not.
  const sg = GD.run(S, GD.sgd(0.25), [2, 1], 50), ad = GD.run(S, GD.adam(0.25), [2, 1], 200);
  assert.ok(sg[sg.length - 1].loss > sg[0].loss);
  assert.ok(ad[ad.length - 1].loss < 0.05 * ad[0].loss);
  const ok = GD.run(S, GD.sgd(0.15), [2, 1], 200);
  assert.ok(ok[ok.length - 1].loss < 1e-6);
});
