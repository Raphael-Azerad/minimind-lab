# Good first issues

## 1. Add a KV cache to browser generation (done in 0.2.0, partly)

Implemented and tested for correctness. The 3x speed-up was **not** reached (1.48 s → 1.01 s for 200 tokens), because absolute positions force a recompute on every slide. Follow-up idea: switch to relative/rotary positions so the cache survives sliding.


**Problem:** `generate()` in `app/js/model.js` recomputes the full forward pass over up to 64 tokens for every new character (about 0.8 s for 120 chars). Comparing 4 temperatures takes several seconds.
**Task:** Cache each layer's keys and values, and compute only the new position on each step. Keep `forward()` unchanged for the attention explorer.
**Acceptance:** Generated ids are identical to the uncached version for a fixed seed (add a Node test). Generation is at least 3x faster for 120 tokens. Context cropping beyond `block_size` is handled correctly (when the window slides, the cache must be rebuilt because positions shift).
**Files:** `app/js/model.js`, `tests/model.test.js`.

## 2. Plot learning rate and gradient norm

**Problem:** `metrics.jsonl` already logs `lr` and `grad_norm` at each eval, but panel 4 only plots loss.
**Task:** Add a small second chart (or a toggle) showing lr and grad-norm vs step, with accessible labels and a caption.
**Acceptance:** It uses only real exported metrics, works at 390 px width, and respects reduced motion. No new dependencies.
**Files:** `app/js/app.js`, `app/index.html`, `app/css/style.css`.

## 3. Add a held-out "hand-written only" evaluation

**Problem:** The val split comes from the same template generator as the training data, so val loss overstates generalization.
**Task:** In `train.py`, evaluate the loss on the hand-written paragraphs from `data/make_corpus.py` (`HANDWRITTEN`) and log it as `handwritten_loss`. Show it in the training panel with an explanation. Note that these paragraphs also appear in training. For a clean test, write 5 new paragraphs that are kept out of the corpus.
**Acceptance:** A new metric appears in `metrics.jsonl` and in the app, the README explains it, and the tests still pass.
**Files:** `minimind/train.py`, `data/`, `app/js/app.js`, `README.md`.
