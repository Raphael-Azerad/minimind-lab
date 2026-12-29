# Learning with MiniMind

This guide explains how a small language model works, using the real files in this folder. Read it next to the code and the browser lab.

## 1. The big picture

The model reads some characters and assigns a probability to every possible next character. Training nudges millions of numbers so that the character that actually came next in the corpus gets a higher probability. Generation repeats one loop: predict, pick one character, append it, predict again.

## 2. Tokens (minimind/tokenizer.py)

A *token* is the unit the model reads. Here one token is one character. The vocabulary is the sorted set of characters in the corpus, plus `<unk>` at id 0 for any character never seen. "We" becomes `[41, 47]`. Try it in panel 2 of the lab, including a character such as `Ü`, which maps to 0.

## 3. Vectors, matrices, embeddings

- A **vector** is a list of numbers, such as `[0.1, -0.3, ...]`. Here each one has 64 entries (`d_model`).
- A **matrix** is a table of numbers. Multiplying a vector by a matrix (`x @ W`) mixes the vector's entries into a new vector.
- An **embedding** is a learned vector for each token: row `id` of the matrix `tok_emb` (69 × 64). The model also learns a vector for each *position*, `pos_emb` (64 × 64), and adds the two. See `forward()` in `minimind/model.py`: `x = params["tok_emb"][idx] + params["pos_emb"][:T]`.

## 4. Softmax: scores to probabilities

The model's last layer produces one score (logit) `z_i` for each of the 69 characters. Softmax turns these scores into probabilities:

    p_i = exp(z_i) / Σ_j exp(z_j)

The results are all positive and sum to 1. Subtracting `max(z)` first changes nothing mathematically and prevents overflow (`softmax()` in model.py).

**Temperature** divides the logits by T before softmax. Low T sharpens the distribution, T → 0 means always pick the top character (greedy), and high T flattens it toward uniform.

## 5. Cross-entropy, worked example

Loss = −log(probability given to the correct next token), averaged over positions.

Say there are 3 possible tokens, logits `z = [2.0, 1.0, 0.1]`, and the correct answer is token 0.
- exp: `[7.389, 2.718, 1.105]`, sum = 11.212
- p = `[0.659, 0.242, 0.099]`
- loss = −ln(0.659) = **0.417**

If the model had been confidently wrong (p_correct = 0.01), the loss would be 4.6. A uniform guess over V tokens gives ln V. For V = 69 that is **4.234**, and the untrained model scores 4.242 on validation, almost exactly that value. The trained model reaches 0.2015, so on average it gives the correct next character a probability of about e^−0.2 ≈ 0.82.

Gradient of the loss with respect to the logits: `dz = p − onehot(target)`. For the example above that is `[−0.341, 0.242, 0.099]`. This is the first line of `backward()`.

## 6. Gradient descent

A gradient tells you how the loss changes if you nudge each parameter. Moving every parameter a little *against* its gradient lowers the loss: `θ ← θ − lr · ∂L/∂θ`. One such update on a random batch of 32 sequences × 64 characters is one training step. `train.py` runs 4000 of them.

## 7. Backpropagation (the chain rule, by hand)

`backward()` walks the network in reverse. Each layer receives `dy` (how the loss changes with its output) and returns `dx` (how the loss changes with its input), plus gradients for its own weights.

- **Linear** `y = xW + b`: `dW = xᵀ dy`, `db = Σ dy`, `dx = dy Wᵀ`.
- **Residual** `y = x + f(x)`: the gradient flows through *both* paths and the two contributions add (`dx = dx + dh2` in the code).
- **LayerNorm** `y = g·x̂ + b` with `x̂ = (x−μ)/σ`: because μ and σ depend on every input, `dx = (1/(Nσ)) · (N·dx̂ − Σdx̂ − x̂·Σ(dx̂·x̂))` (`ln_bwd`).
- **Attention** `P = softmax(QKᵀ/√d)`, `O = PV`:
  `dV = Pᵀ dO`, `dP = dO Vᵀ`, softmax backward `dS = P ⊙ (dP − rowsum(dP ⊙ P))`, then `dQ = dS K/√d`, `dK = dSᵀ Q/√d` (`attn_bwd`).
- **Embedding lookup**: gradients are scatter-added into the rows that were used (`np.add.at`).

How do we know all of this is right? `test_numerical_gradient_check` nudges individual weights by ±1e-5, measures the change in loss, and compares that to the analytic gradient. They agree to about 1e-7 relative error.

## 8. Adam / AdamW (minimind/optim.py)

Plain gradient descent uses one step size for every weight. Adam keeps a running mean of the gradients (`m`, momentum) and of the squared gradients (`v`), then steps by `m / (√v + ε)`. Each weight therefore gets a step that is roughly normalized, with bias correction for the first steps. AdamW also shrinks weight matrices slightly toward zero on every step (weight decay), which acts as a simple regularizer.

## 9. Attention

Each position builds a *query* ("what am I looking for?"), a *key* ("what do I contain?") and a *value* ("what will I hand over?"). The score between position i and an earlier position j is `q_i · k_j / √d`. Softmax over j gives weights, and the output is the weighted mix of the values. The **causal mask** forbids j > i, because during generation the future does not exist yet. With 4 heads, the model runs 4 such lookups in parallel on 16-dimensional slices. Panel 7 shows the real weights. Remember: attention weights show where a head reads from. They are not an explanation of why the model predicted something.

## 10. Held-out evaluation, generalization and overfitting

Since 0.2.0 the corpus is split **by document**: every 8th hand-written paragraph goes to `data/val.txt` and the model never trains on it. (A random-character or contiguous split of templated text leaks: the val text is made by the same generator, so the model can score well just by learning the template. That is what happened in 0.1.0, where val loss was 0.20.) Val loss is now computed over every 64-token window of the held-out paragraphs, so it is the same set each time and not a noisy sample.

What the shipped run shows (real numbers): held-out loss falls from 4.149 to **1.726 at step 900**, below the bigram baseline (2.339), then **rises** to 2.281 at step 2400 while train loss keeps falling to 0.774. That divergence is overfitting: with 35k training characters and 112k parameters, the model starts memorizing training paragraphs. The fix used here is early stopping: the trainer keeps the weights with the lowest val loss as the `best` checkpoint. Other fixes would be more data, dropout or a smaller model. Use the hero slider to watch the val dot turn upward. `test_tiny_dataset_overfits` shows the extreme case on purpose.

## 11. KV cache (app/js/model.js)

When generating, step k recomputes keys and values for every earlier token, though they have not changed. A KV cache stores each layer's `k_j` and `v_j` rows. A new token then computes only its own q, k, v (one row), appends k and v, and attends over the cache: O(T) work per layer instead of O(T²). The catch in MiniMind: positions are **absolute** learned embeddings. Once the text exceeds the 64-token window, the window slides by one, every token moves to a new position, and every cached key and value is stale. The code detects this (the new context is not "old context + 1 token") and recomputes the window. So the cache speeds up the first 64 tokens only. Models with relative or rotary positions can keep (most of) the cache when sliding. The test checks that cached logits match full recompute to 1e-5 over a 100-token generation that slides.

## 12. Adam vs SGD, worked example

Take the elongated bowl `f(x, y) = 0.5 (x² + 10 y²)`, gradient `(x, 10y)`, start at `(2, 1)`, lr = 0.1.

- **SGD:** gradient (2, 10), step `p − 0.1·g` = (2 − 0.2, 1 − 1.0) = **(1.8, 0)**. The steep y direction moved 5× farther than x. With lr above 2/10 = 0.2, the y coordinate overshoots more each step (factor |1 − 10·lr| > 1) and SGD **diverges**; at lr 0.25 the loss is above 1e13 after 50 steps.
- **Adam (β1 0.9, β2 0.99, step 1):** `m = 0.1g`, `v = 0.01g²`; bias-corrected `m̂ = g`, `v̂ = g²`, so the step is `lr · g/|g|` = 0.1 in each coordinate: **(1.9, 0.9)**. Both directions move by the same amount regardless of steepness. At lr 0.25, Adam reaches loss < 1e-8 in 200 steps where SGD diverges.

These exact numbers are unit tests (`tests/model.test.js`). Try it in panel 8: click a start point and move the lr slider past 0.2.

---

## Exercises

1. **Uniform baseline.** Without running code, what loss would a model that outputs equal probabilities give? Check your answer in panel 4.
   *Hint:* every token gets probability 1/V.
2. **Temperature by hand.** For logits `[2, 1, 0]`, compute the softmax at T = 1 and at T = 0.5.
   *Hint:* divide the logits by T first.
3. **Count parameters.** Compute the parameter count of one attention block (Wqkv, bqkv, Wo, bo) for D = 64, and check it against the architecture panel.
   *Hint:* Wqkv is D × 3D.
4. **Break the mask.** In `attn_fwd`, comment out the masking line and run `python3 -m unittest discover tests`. Which test fails, and why?
   *Hint:* look for the test that perturbs a future token.
5. **Swap GELU for ReLU.** Change `gelu_fwd`/`gelu_bwd` to ReLU (in Python *and* JS), then run the gradient check and both test suites. Does training still beat the bigram?
   *Hint:* ReLU's derivative is `x > 0`. The fixture test will fail until you re-export.

## Solutions

1. ln 69 ≈ 4.234.
2. T = 1: `[0.665, 0.245, 0.090]`. T = 0.5 (logits `[4, 2, 0]`): `[0.867, 0.117, 0.016]`. The distribution is sharper.
3. 64·192 + 192 + 64·64 + 64 = 16,640 per layer, so 33,280 for the two layers, which matches the "attention" row.
4. `test_causal_mask_no_future_leak` fails: changing token 5 now changes the logits at positions 0–4, because they can attend to it. The Python/JS fixture test still passes (both are consistent), but the JS causal test fails if you also remove the mask in JS.
5. `gelu_bwd` becomes `dy * (x > 0)`. The gradient check passes, except possibly at exact zeros. Retrain with `configs/small.json`. In our expectation ReLU also beats the bigram by a large margin on this corpus, but measure it rather than trust us.

## 10 interview questions

1. **Why divide attention scores by √d?** The dot product of random d-dim vectors has variance ∝ d. Without scaling, softmax saturates and gradients vanish.
2. **What does the causal mask do and why?** It sets future scores to −∞, so each position predicts using only the past. That matches generation, where the future is unknown.
3. **Why pre-LayerNorm?** Normalizing the input of each sublayer and keeping a clean residual path gives stable gradients without careful warmup tuning.
4. **What is the gradient of softmax cross-entropy with respect to the logits?** `p − onehot(y)`.
5. **Why positional embeddings?** Attention by itself is permutation-invariant. It cannot tell "ab" from "ba" without position information.
6. **What does a bigram model miss that attention captures?** Any dependency longer than one character, such as matching a name used earlier or the format of a log line.
7. **How do you verify a hand-written backward pass?** Use a numerical gradient check with central differences, in float64, on a tiny model.
8. **What does temperature 0 mean?** Greedy argmax decoding. It is deterministic and often repetitive ("the the the").
9. **Why AdamW instead of Adam with L2?** With adaptive steps, L2 added to the gradient gets rescaled per parameter. Decoupled decay shrinks the weights uniformly, as intended.
10. **The val loss is 0.20. Is this a good language model?** Not in general. The corpus is templated, so it is easy to predict. The val set shares that distribution, so the number says little about out-of-distribution text.
