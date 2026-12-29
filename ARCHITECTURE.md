# Architecture

## Data flow

```
data/handwritten/*.txt → data/make_corpus.py → data/corpus.txt (train docs) + data/val.txt (held-out docs)
        │ minimind.data (UTF-8 + 2 MB cap, load_train_val, seeded batches, full-pass eval windows)
        ▼
minimind.tokenizer (chars, id 0 = <unk>) ──► minimind.bigram (count baseline)
        ▼
minimind.model  forward()/backward()  ◄── minimind.optim (AdamW + clipping)
        ▼
minimind.train → runs/<name>/{metrics.jsonl, baseline.json, samples.json, ckpt_*.npz}
        ▼
minimind.export → app/data/run.js  (window.MINIMIND = {...})
        ▼
app/js/model.js (forward pass + KV cache) + app/js/gd.js (optimizer toy) + app/js/app.js (hero + 8 panels)
```

## Model (minimind/model.py)

Decoder-only, pre-LayerNorm:

```
x0 = E_tok[ids] + E_pos[0..T)                       (T, D)
for each layer:
   x = x + Wo · MHA(LN1(x))   causal, H heads of size D/H
   x = x + W2 · GELU(W1 · LN2(x))                   hidden 4D
logits = LN_f(x) · W_out + b_out                    (T, V)
loss = mean cross-entropy(softmax(logits), next ids)
```

- Every operation has a matching backward function: `ln_bwd`, `gelu_bwd` (tanh approximation), `attn_bwd` (it includes the softmax Jacobian-vector product `dS = P ⊙ (dP − Σ dP⊙P)`), plus the embedding scatter-add with `np.add.at`.
- The causal mask sets future scores to −1e9 before softmax, so their probabilities are exactly 0 and their gradients vanish.
- A numerical gradient check (`tests/test_minimind.py`) compares every parameter tensor against central differences in float64. The worst relative error is about 4e-7.
- Training runs in float32. The gradient check runs in float64.
- Initialization uses N(0, 0.02), and the residual projections are scaled by 1/√(2L).

## Optimizer (minimind/optim.py)

AdamW (β = 0.9, 0.99) with decoupled weight decay applied only to the weight matrices (`W*`). Gradients are clipped to a global norm of 1.0. The learning rate uses linear warmup for 100 steps, then cosine decay to `min_lr` (implemented in `train.py`).

## Export format (app/data/run.js)

`{version, config (incl. param_count, param_groups, split), vocab, metrics[], baseline{bigram_val_loss, uniform_loss, probs[V][V], bigram_sample}, corpusStats, checkpoints{init,s50,s150,s300,s600,s1200,s2000,final,best: {step, weights{name:{shape,b64}}, samples[]}}, fixture{text, ids, logits}, device}`

Weights are base64-encoded little-endian Float32 with no extra quantization, so the file is exact (5.5 MB for 9 checkpoints). `fixture` holds the Python float64 logits for a fixed input. `tests/model.test.js` checks that the JS forward pass reproduces them (max abs diff < 1e-3).

## Browser (app/)

The page uses classic `<script>` tags in this order: `data/run.js`, `js/model.js` (UMD, so Node tests can `require` the same file), then `js/app.js`. Nothing is fetched, which is why it works over `file://`. Generation uses a **KV cache** (`KVCache` in model.js): each layer stores the key and value rows of the current window, so a new token computes one row and attends over the cached keys. Positions are absolute (learned `E_pos`), so once the context exceeds 64 tokens and the window slides, every cached key is stale and the window is recomputed from scratch. In practice that means the cache helps for the first 64 tokens and full recompute is needed afterwards: 200 tokens take 1.01 s cached vs 1.48 s uncached in Node. A test checks cached logits equal full recompute within 1e-5 over 100 tokens (including the slide). The attention explorer can drop the mask to show an **illustrative** unmasked pattern, and the page labels it that way.

## Training and evaluation (0.2.0)

- Split by **document**: every 8th hand-written paragraph goes to `data/val.txt`, the rest to `data/corpus.txt`. No held-out paragraph appears in training (tested).
- Val loss is a deterministic pass over all non-overlapping 64-token windows of the held-out text; train loss is still an 8-batch random estimate.
- Checkpoints: `init`, `s<step>` for `ckpt_steps` in the config, `final`, and `best` (weights with the lowest val loss seen at any eval).

## Browser panels added in 0.2.0

- **Watch it learn** (hero): steps through the chronological checkpoints; each frame runs the checkpoint's own weights in the browser (sample + next-char probabilities). Nothing is pre-rendered except the loss curve, which is the logged metrics.
- **Parameter calculator**: `paramCount(cfg)` in model.js, tested to equal the exported model's real count.
- **Gradient descent toy** (`app/js/gd.js`): two analytic 2-D surfaces with exact gradients; SGD and Adam (same update as `optim.py`, no weight decay) from a clicked start point.
