# Changelog

## 0.2.0

- Corpus: 37.6 KB of new original hand-written prose (field notes, stories, explanations, journal) in `data/handwritten/`. Template generation is now optional (`--templates`, training-only, off by default).
- Held-out evaluation: validation = 23 whole paragraphs never trained on (split by document); val loss is a deterministic full pass.
- Retrained (2400 steps, 114.6 s): best held-out val 1.726 at step 900 vs bigram 2.339; overfits afterwards (final 2.281). Shown honestly in the app.
- 9 exported checkpoints (init, 50, 150, 300, 600, 1200, 2000, final, best) with real samples; `best` = early stopping.
- "Watch it learn" hero: replay over checkpoints with loss marker, live sample and next-char bars from that checkpoint's weights.
- KV cache for JS generation, with recompute when the window slides; tested equal to full recompute within 1e-5.
- Gradient descent toy (SGD vs Adam on 2-D surfaces), tested in Node.
- Architecture explorer shows real tensor values at each stage; parameter-count calculator (tested against the real model).
- Polish: stat-card grid, attention heatmap sized for 390 px, reduced-motion aware animation.
- Tests: 21 Python, 12 Node (incl. a stub-DOM smoke test of app.js).

## 0.1.0

- NumPy decoder-only Transformer with manual backward pass, verified by a numerical gradient check.
- Character tokenizer with `<unk>`, corpus validation, 90/10 split, add-k bigram baseline.
- AdamW, gradient clipping, warmup + cosine schedule, a CLI trainer with time cap, checkpoints (init/early/mid/final) and clean Ctrl-C handling.
- Original partly-synthetic corpus (220k chars).
- Exporter to `app/data/run.js` with exact Float32 weights and a Python logits fixture.
- Browser lab: corpus, tokenizer, architecture, training curves, generation, checkpoint comparison, attention.
- 18 Python tests and 5 Node tests.
