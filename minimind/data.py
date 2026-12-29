"""Corpus loading, validation, split and batch sampling."""
import os
import numpy as np

MAX_BYTES = 2 * 1024 * 1024
DEFAULT_CORPUS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "corpus.txt")


def val_path_for(corpus_path):
    """Held-out file that sits next to the corpus (data/val.txt), or None if absent."""
    p = os.path.join(os.path.dirname(os.path.abspath(corpus_path)), "val.txt")
    return p if os.path.exists(p) else None


def load_train_val(path=DEFAULT_CORPUS):
    """Returns (train_text, val_text, mode). Uses the held-out val.txt (split by document) when present,
    otherwise falls back to the old contiguous 90/10 character split (mode 'contiguous')."""
    text = load_corpus(path)
    vp = val_path_for(path)
    if vp:
        with open(vp, encoding="utf-8") as f:
            return text, f.read(), "held-out documents"
    n = int(len(text) * 0.9)
    return text[:n], text[n:], "contiguous"


def eval_windows(data, block_size):
    """Every non-overlapping (x, y) window of the data: deterministic full-pass evaluation."""
    data = np.asarray(data, dtype=np.int64)
    n = (len(data) - 1) // block_size
    x = np.stack([data[i * block_size:(i + 1) * block_size] for i in range(n)])
    y = np.stack([data[i * block_size + 1:(i + 1) * block_size + 1] for i in range(n)])
    return x, y


def load_corpus(path=DEFAULT_CORPUS, max_bytes=MAX_BYTES):
    size = os.path.getsize(path)
    if size > max_bytes:
        raise ValueError("corpus is %d bytes; limit is %d" % (size, max_bytes))
    with open(path, "rb") as f:
        raw = f.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValueError("corpus must be UTF-8: %s" % e)
    if len(text) < 1000:
        raise ValueError("corpus too small (%d chars)" % len(text))
    return text


def split(ids, frac=0.9):
    """Contiguous split: first 90% train, last 10% validation (no overlap)."""
    ids = np.asarray(ids, dtype=np.int64)
    n = int(len(ids) * frac)
    return ids[:n], ids[n:]


def get_batch(data, batch_size, block_size, rng):
    ix = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[i:i + block_size] for i in ix])
    y = np.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y


def corpus_stats(text, tok, train, val, top=20):
    from collections import Counter
    c = Counter(text)
    return {
        "chars": len(text),
        "bytes": len(text.encode("utf-8")),
        "tokens": len(text),
        "vocab_size": tok.vocab_size,
        "train_tokens": int(len(train)),
        "val_tokens": int(len(val)),
        "lines": text.count("\n"),
        "top_tokens": [[ch, n] for ch, n in c.most_common(top)],
    }
