// Headless smoke test: runs app/js/app.js against a stub DOM in Node (no browser), drives the main controls,
// and checks that every element id the script uses exists in app/index.html.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const APP = path.join(__dirname, "../app");
const html = fs.readFileSync(path.join(APP, "index.html"), "utf8");
const appSrc = fs.readFileSync(path.join(APP, "js/app.js"), "utf8");

function makeEl(id) {
  const handlers = {};
  return {
    id, handlers, innerHTML: "", textContent: "", value: "", hidden: false, disabled: false, max: 0,
    style: {}, dataset: {}, options: [], attrs: {},
    addEventListener(type, fn) { (handlers[type] = handlers[type] || []).push(fn); },
    fire(type, ev) { (handlers[type] || []).forEach((fn) => fn.call(this, ev || { target: this })); },
    add(opt) { this.options.push(opt); if (this.options.length === 1) this.value = opt.value; },
    setAttribute(k, v) { this.attrs[k] = v; }, getAttribute(k) { return this.attrs[k]; },
    querySelectorAll() { return []; }, appendChild() {}, insertAdjacentHTML() {},
    getBoundingClientRect() { return { left: 0, top: 0, width: 400, height: 400 }; }
  };
}

function boot() {
  const els = {}, timers = [];
  const document = {
    getElementById(id) { return els[id] || (els[id] = makeEl(id)); },
    createElement() { return makeEl(""); }
  };
  // Seed input defaults from the HTML value="..." attributes.
  html.replace(/id="([^"]+)"[^>]*?value="([^"]*)"/g, (_, id, v) => { document.getElementById(id).value = v; });
  const win = {
    document,
    matchMedia: () => ({ matches: false }),
    setTimeout: (fn) => { timers.push(fn); return timers.length; },
    setInterval: (fn) => { timers.push(fn); return timers.length; },
    clearInterval: () => {},
    Option: function (text, value) { this.text = text; this.value = value; }
  };
  const ctx = vm.createContext(Object.assign(win, { window: win, console, Math, JSON, Number, String, Array, Object, Float64Array, Float32Array, Uint8Array, Buffer, isFinite, parseInt, parseFloat, Set }));
  win.self = win;
  for (const f of ["data/run.js", "js/model.js", "js/gd.js", "js/app.js"]) vm.runInContext(fs.readFileSync(path.join(APP, f), "utf8"), ctx, { filename: f });
  return { els, timers, ctx };
}

test("every element id used by app.js exists in index.html", () => {
  const used = new Set([...appSrc.matchAll(/\$\("([a-z0-9-]+)"\)/g)].map((m) => m[1]));
  ["g-ckpt", "a-ckpt"].forEach((x) => used.add(x));
  const missing = [...used].filter((id) => !html.includes('id="' + id + '"'));
  assert.deepStrictEqual(missing, []);
});

test("app boots on the stub DOM and the hero, calculator, GD toy and generator work", () => {
  const { els, timers } = boot();
  // Hero: renders the first checkpoint live, then slider + play step through the recorded checkpoints.
  assert.match(els["h-label"].textContent, /^1 \/ \d+ · step 0 · train/);
  assert.ok(els["h-sample"].innerHTML.length > 100);
  assert.match(els["h-src"].textContent, /live/);
  assert.match(els["h-chart"].innerHTML, /circle/);
  const slider = els["h-slider"];
  slider.value = String(slider.max); slider.fire("input");
  assert.match(els["h-label"].textContent, /step \d+/);
  assert.ok(!/step 0 ·/.test(els["h-label"].textContent));
  els["h-play"].fire("click");
  assert.match(els["h-play"].innerHTML, /Pause/);
  // Param calculator: equals the trained model, then scales with layers.
  assert.match(els["pc-out"].innerHTML, /= the trained model/);
  els["pc-l"].value = "4"; els["pc-l"].fire("input");
  assert.match(els["pc-out"].innerHTML, /× the trained model/);
  els["pc-h"].value = "5"; els["pc-h"].fire("input");
  assert.match(els["pc-out"].innerHTML, /divisible/);
  // GD toy: click a start point, both paths drawn.
  els["gd-plot"].fire("click", { clientX: 100, clientY: 100 });
  assert.match(els["gd-out"].innerHTML, /SGD/);
  assert.match(els["gd-out"].innerHTML, /Adam/);
  assert.ok((els["gd-plot"].innerHTML.match(/polyline/g) || []).length === 2);
  // Architecture explorer shows real numbers (attention stage selected by default), stats grid has 8 cards.
  assert.match(els["stage-detail"].innerHTML, /attention output/);
  assert.match(els["stage-detail"].innerHTML, /-?\d\.\d{3}/);
  assert.strictEqual((els["train-stats"].innerHTML.match(/class="stat"/g) || []).length, 8);
  // Generator: click, run the deferred work, inspect step output.
  els["g-run"].fire("click");
  timers.splice(0).forEach((fn) => { try { fn(); } catch (e) { if (!/getBoundingClientRect|closest/.test(String(e))) throw e; } });
  assert.ok(els["g-out"].innerHTML.length > 50);
  assert.ok(els["g-probs"].innerHTML.includes("bar"));
});
