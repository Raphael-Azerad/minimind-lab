"""Train MiniMind.  python3 -m minimind.train --config configs/small.json [--steps N --lr X --max_seconds S --out runs/latest]

Writes runs/<out>/metrics.jsonl, baseline.json, samples.json, ckpt_<name>.npz for init, s<step> (cfg
"ckpt_steps"), final, and best (lowest held-out val loss seen at any eval = early stopping). Val loss is a deterministic full pass over the held-out documents (data/val.txt).
Ctrl-C saves a 'final' checkpoint at the current step and exits cleanly.
"""
import argparse
import json
import math
import os
import signal
import time

import numpy as np

from . import data as D
from .bigram import Bigram
from .model import init_params, forward, backward, count_params, save_checkpoint, generate
from .optim import AdamW, clip_grads
from .tokenizer import CharTokenizer

PROMPTS = ["The river ", "A model ", "Monday. "]


def lr_at(step, cfg):
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    frac = min(1.0, (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"]))
    return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * frac))


def estimate_loss(params, cfg, split_data, rng):
    losses = []
    for _ in range(cfg["eval_batches"]):
        x, y = D.get_batch(split_data, cfg["batch_size"], cfg["block_size"], rng)
        losses.append(forward(params, cfg, x, y)[1])
    return float(np.mean(losses))


def full_loss(params, cfg, split_data, max_windows=256):
    x, y = D.eval_windows(split_data, cfg["block_size"])
    x, y = x[:max_windows], y[:max_windows]
    return float(forward(params, cfg, x, y)[1])


def samples_for(params, cfg, tok, seed=0, n=160):
    out = []
    for i, p in enumerate(PROMPTS):
        rng = np.random.default_rng(seed + i)
        ids = generate(params, cfg, tok.encode(p), n, rng, temperature=0.8)
        out.append({"prompt": p, "temperature": 0.8, "text": tok.decode(ids)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/small.json")
    ap.add_argument("--corpus", default=D.DEFAULT_CORPUS)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--eval_interval", type=int)
    ap.add_argument("--max_seconds", type=float)
    ap.add_argument("--out", default="runs/latest")
    a = ap.parse_args(argv)
    signal.signal(signal.SIGINT, signal.default_int_handler)  # Ctrl-C -> KeyboardInterrupt -> clean save
    with open(a.config) as f:
        cfg = json.load(f)
    for k in ("steps", "lr", "seed", "eval_interval", "max_seconds"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)

    train_text, val_text, split_mode = D.load_train_val(a.corpus)
    tok = CharTokenizer.from_text(train_text + val_text)
    cfg["vocab_size"] = tok.vocab_size
    cfg["split"] = split_mode
    train, val = np.array(tok.encode(train_text)), np.array(tok.encode(val_text))
    os.makedirs(a.out, exist_ok=True)

    big = Bigram(tok.vocab_size, k=0.1).fit(train)
    baseline = {"bigram_val_loss": big.loss(val), "bigram_train_loss": big.loss(train),
                "uniform_loss": math.log(tok.vocab_size), "k": 0.1}
    rng_b = np.random.default_rng(0)
    baseline["bigram_sample"] = tok.decode(big.sample(tok.encode("M")[0], 160, rng_b, 0.8))
    with open(os.path.join(a.out, "baseline.json"), "w") as f:
        json.dump(baseline, f, indent=1)
    with open(os.path.join(a.out, "tokenizer.json"), "w") as f:
        f.write(tok.to_json())
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)

    params = init_params(cfg, seed=cfg["seed"])
    print("params: %d  vocab: %d  train tokens: %d  val tokens: %d" % (count_params(params), tok.vocab_size, len(train), len(val)))
    print("bigram val loss: %.4f   uniform ln(V): %.4f" % (baseline["bigram_val_loss"], baseline["uniform_loss"]))
    opt = AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(cfg["seed"])
    erng = np.random.default_rng(cfg["seed"] + 1)
    marks = {"s%d" % s: s for s in cfg.get("ckpt_steps", [cfg["steps"] // 10, cfg["steps"] // 2]) if 0 < s < cfg["steps"]}
    samples = {}
    mpath = os.path.join(a.out, "metrics.jsonl")
    mf = open(mpath, "w")

    best = {"val": float("inf"), "step": 0, "params": None}

    def checkpoint(name, step, p=None):
        p = params if p is None else p
        save_checkpoint(os.path.join(a.out, "ckpt_%s.npz" % name), p, cfg, step)
        samples[name] = {"step": step, "samples": samples_for(p, cfg, tok)}
        with open(os.path.join(a.out, "samples.json"), "w") as f:
            json.dump(samples, f, indent=1, ensure_ascii=False)

    def log_eval(step, train_loss, elapsed, lr, gnorm):
        rec = {"step": step, "train_loss": estimate_loss(params, cfg, train, erng),
               "val_loss": full_loss(params, cfg, val), "batch_loss": train_loss,
               "lr": lr, "grad_norm": gnorm, "elapsed": round(elapsed, 2),
               "tokens": step * cfg["batch_size"] * cfg["block_size"]}
        if rec["val_loss"] < best["val"]:  # early stopping: remember the weights with the lowest held-out loss
            best.update(val=rec["val_loss"], step=step, params={k: v.copy() for k, v in params.items()})
        mf.write(json.dumps(rec) + "\n")
        mf.flush()
        print("step %5d  train %.4f  val %.4f  lr %.5f  %.1fs" % (step, rec["train_loss"], rec["val_loss"], lr, elapsed))
        return rec

    log_eval(0, None, 0.0, 0.0, 0.0)
    checkpoint("init", 0)
    t0 = time.time()
    step, loss, lr, gnorm = 0, None, 0.0, 0.0
    try:
        for step in range(1, cfg["steps"] + 1):
            x, y = D.get_batch(train, cfg["batch_size"], cfg["block_size"], rng)
            _, loss, cache = forward(params, cfg, x, y)
            grads = backward(params, cfg, cache)
            gnorm = clip_grads(grads, cfg["grad_clip"])
            lr = lr_at(step - 1, cfg)
            opt.step(params, grads, lr)
            elapsed = time.time() - t0
            if step % cfg["eval_interval"] == 0 or step == cfg["steps"]:
                log_eval(step, loss, elapsed, lr, gnorm)
            for name, s in marks.items():
                if step == s:
                    checkpoint(name, step)
            if elapsed > cfg["max_seconds"]:
                print("time budget reached at step %d" % step)
                if step % cfg["eval_interval"]:
                    log_eval(step, loss, elapsed, lr, gnorm)
                break
    except KeyboardInterrupt:
        print("\ninterrupted at step %d; saving final checkpoint" % step)
        log_eval(step, loss, time.time() - t0, lr, gnorm)
    checkpoint("final", step)
    checkpoint("best", best["step"], best["params"])
    print("best held-out val %.4f at step %d (saved as ckpt_best)" % (best["val"], best["step"]))
    mf.close()
    print("done: %d steps in %.1fs -> %s" % (step, time.time() - t0, a.out))


if __name__ == "__main__":
    main()
