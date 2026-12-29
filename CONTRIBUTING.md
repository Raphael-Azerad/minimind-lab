# Contributing

- Keep it dependency-free: Python 3.9+ with NumPy only. The app uses plain HTML/CSS/JS with classic scripts (it must keep working over `file://`).
- Any change to the model math must change **both** `minimind/model.py` and `app/js/model.js`, then:
  ```
  python3 -m unittest discover tests     # includes the numerical gradient check
  python3 -m minimind.train --config configs/small.json && python3 -m minimind.export
  npm test                               # JS logits must still match Python
  ```
- Never hand-edit `app/data/run.js`. Regenerate it with `minimind.export`.
- Report numbers honestly. If a change makes the model worse than the bigram, say so.
- Keep training runs short (`max_seconds`) so they don't hog the machine.
