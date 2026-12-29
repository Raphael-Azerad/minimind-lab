/* Gradient-descent toy (UMD: browser global `MiniGD`, or require() in Node).
   Two 2-parameter loss surfaces with exact analytic gradients, plus SGD and Adam steppers.
   Adam uses the same update as minimind/optim.py (betas 0.9/0.99, eps 1e-8, bias correction, no decay). */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.MiniGD = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  var SURFACES = {
    // Elongated bowl: 10x steeper in y than in x. Minimum 0 at (0, 0).
    bowl: {
      label: "Elongated bowl  f = 0.5 (x\u00b2 + 10 y\u00b2)",
      range: [-3, 3, -3, 3], min: [0, 0],
      f: function (x, y) { return 0.5 * (x * x + 10 * y * y); },
      grad: function (x, y) { return [x, 10 * y]; }
    },
    // Rosenbrock "banana" (scaled): curved narrow valley. Minimum 0 at (1, 1).
    banana: {
      label: "Banana valley  f = (1 \u2212 x)\u00b2 + 5 (y \u2212 x\u00b2)\u00b2",
      range: [-2, 2, -1, 3], min: [1, 1],
      f: function (x, y) { return (1 - x) * (1 - x) + 5 * (y - x * x) * (y - x * x); },
      grad: function (x, y) { return [-2 * (1 - x) - 20 * x * (y - x * x), 10 * (y - x * x)]; }
    }
  };

  function sgd(lr) {
    return { step: function (p, g) { return [p[0] - lr * g[0], p[1] - lr * g[1]]; } };
  }

  function adam(lr, b1, b2, eps) {
    b1 = b1 == null ? 0.9 : b1; b2 = b2 == null ? 0.99 : b2; eps = eps == null ? 1e-8 : eps;
    var m = [0, 0], v = [0, 0], t = 0;
    return {
      step: function (p, g) {
        t++;
        var c1 = 1 - Math.pow(b1, t), c2 = 1 - Math.pow(b2, t), out = [0, 0];
        for (var i = 0; i < 2; i++) {
          m[i] = b1 * m[i] + (1 - b1) * g[i];
          v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
          out[i] = p[i] - lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + eps);
        }
        return out;
      }
    };
  }

  /* Run n steps from start; returns [{x, y, loss}] including the start. Stops early if it diverges. */
  function run(surface, opt, start, n) {
    var p = start.slice(), path = [{ x: p[0], y: p[1], loss: surface.f(p[0], p[1]) }];
    for (var k = 0; k < n; k++) {
      p = opt.step(p, surface.grad(p[0], p[1]));
      var L = surface.f(p[0], p[1]);
      path.push({ x: p[0], y: p[1], loss: L });
      if (!isFinite(L) || Math.abs(p[0]) > 1e6 || Math.abs(p[1]) > 1e6) break;
    }
    return path;
  }

  return { SURFACES: SURFACES, sgd: sgd, adam: adam, run: run };
});
