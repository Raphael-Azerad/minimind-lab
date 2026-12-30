# MiniMind Lab

Watch a tiny character Transformer learn, then explore its attention and next-token predictions in your browser.

![MiniMind Lab in action](screenshots/demo.gif)

[**Try the live demo →**](https://raphael-azerad.github.io/minimind-lab/app/) · [MIT license](LICENSE)

**Run locally** · [Download ZIP](https://github.com/Raphael-Azerad/minimind-lab/archive/refs/heads/main.zip), extract it and open `app/index.html` in a browser. No account or server required.

**Try this** · Press **Play** under Watch it learn. Compare the same prompt at an early checkpoint and the final one, then inspect an attention head.

[Still image](screenshots/hero.png) · [Architecture](ARCHITECTURE.md) · [Learn by building](LEARNING.md) · [First contributions](GOOD-FIRST-ISSUES.md) · [Changelog](CHANGELOG.md)

---

A tiny decoder-only Transformer, written from scratch in **NumPy with hand-written backpropagation**, trained on CPU in about three minutes, then opened up in a dependency-free browser lab. The browser runs the model's forward pass again in plain JavaScript from the exported weights. Generation, next-token probabilities and attention maps are computed live from the trained weights; none of them are pre-rendered.

It is a teaching instrument and not a chatbot. Since 0.2.0 it is trained on about 40k characters of training prose and evaluated on **held-out paragraphs it never saw**, so its val loss measures real (small-scale) generalization. The page opens with **Watch it learn**: a replay over the 8 saved checkpoints of the real run, showing the loss point, a sample generated live from that checkpoint's weights, and next-character probabilities.

## Quick start

- **See the lab:** double-click `Start MiniMind.command`, or open `app/index.html` in a browser. It works over `file://` with no server.
- **Retrain (about 1 minute):** double-click `Train MiniMind.command`. It checks for NumPy, trains a short run into `runs/quick`, and exports it to `app/data/run.js`. Note that this **replaces** the shipped 2400-step run in the app.
- **Full experiment from a terminal:**
  ```
  python3 -m minimind.train --config configs/small.json      # ~2 min, capped by max_seconds
  python3 -m minimind.export                                 # writes app/data/run.js
  ```
  Options: `--steps`, `--lr`, `--seed`, `--eval_interval`, `--max_seconds`, `--out`. Ctrl-C saves a `final` checkpoint and exits cleanly.
- **Rebuild the corpus:** `python3 data/make_corpus.py` (deterministic). It writes `data/corpus.txt` (training) and `data/val.txt` (held-out paragraphs: every 8th document). The old template generator is optional: `python3 data/make_corpus.py --templates 100000` adds ~100k chars of templated mission logs to the **training** file only.

Requirements: Python 3.9+ and NumPy (`requirements.txt`). Node 22+ is needed only for the JS tests.

## Results of the shipped run (real numbers, 0.2.0)

| | value |
|---|---|
| parameters | 112,190 (d_model 64, 4 heads, 2 layers, MLP 4x, context 64) |
| vocabulary | 62 characters (61 + `<unk>`) |
| corpus | 40.1k characters (37.6 KB new in `data/handwritten/` + 16 v0.1 paragraphs), 180 paragraphs → 157 train docs (35,160 tokens) / **23 held-out docs (4,980 tokens)** |
| training | 2400 steps, batch 32×64, AdamW (wd 0.05), cosine lr 3e-3→3e-4, **114.6 s** on CPU (NumPy) |
| uniform guess ln V | 4.127 |
| bigram baseline (add-0.1) held-out val loss | **2.339** (train 2.311) |
| Transformer held-out val loss at step 0 / 300 / 600 / **900 (best)** / 1200 / 2000 / 2400 | 4.149 / 2.096 / 1.803 / **1.726** / 1.762 / 2.095 / 2.281 |
| Transformer train loss at step 900 / 2400 | 1.417 / 0.774 |

Val loss is a deterministic full pass over the held-out paragraphs. The best checkpoint (step 900, saved as `best` = early stopping) beats the bigram by **0.61 nats/char**. After that the model **overfits**: train loss keeps falling while held-out loss rises to 2.281 by step 2400, only slightly better than the bigram. 35k training characters are simply not enough for 112k parameters. The v0.1 number (0.20) was much lower because train and val came from the same template generator; the new number is higher and more honest. The app uses `best` by default; every checkpoint is selectable.

## Tests

```
python3 -m unittest discover tests     # 21 tests, includes a numerical gradient check and the held-out split
npm test                               # 12 Node tests: JS logits match Python, KV cache = full recompute (<1e-5),
                                       # paramCount formula, SGD/Adam toy math, stub-DOM smoke test of app.js
```

## Layout

```
minimind/      tokenizer, data, bigram, model (forward + backward), optim (AdamW), train, export
data/          handwritten/*.txt (original prose), make_corpus.py → corpus.txt (train) + val.txt (held-out)
configs/       small.json (main run), tiny.json (fast smoke run)
app/           index.html, css/, js/model.js (UMD forward pass + KV cache), js/gd.js (optimizer toy), js/app.js (UI), data/run.js
tests/         test_minimind.py, model.test.js, app.smoke.test.js
```

## Limitations

- **Small corpus, clear overfitting.** 35k training characters are not enough for 112k parameters. There is no dropout, so the only defence is early stopping (the `best` checkpoint). Samples at `best` have word-like spelling and common words but no grammar.
- **Narrow style.** The text is original prose written for this project (field notes, short stories, explanations). It says nothing about how the model would do on general English.
- **Character-level tokens only.** There is no BPE or word-piece tokenizer.
- **The KV cache gives a small speed-up.** Once text exceeds the 64-character context, every new character shifts the window and forces a recompute (200 characters: about 1.0 s cached vs 1.5 s uncached in Node).
- **No training in the browser.** Retraining runs in Python (`Train MiniMind.command` or the CLI), and it overwrites `app/data/run.js` (about 5.5 MB with all 9 checkpoints).
- **`Train MiniMind.command` hasn't been run end to end on the 0.2.0 corpus.** It uses the same code path as the shipped run, which was trained directly.

See ARCHITECTURE.md for how it works, and LEARNING.md for the math and exercises.

## License

The original code is available under the [MIT license](LICENSE). Third-party data and assets are excluded and remain subject to their own terms.
