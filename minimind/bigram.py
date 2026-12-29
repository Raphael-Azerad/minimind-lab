"""Count-based bigram baseline with add-k smoothing: P(next | current)."""
import numpy as np


class Bigram:
    def __init__(self, vocab_size, k=0.1):
        self.V = vocab_size
        self.k = k
        self.counts = np.zeros((vocab_size, vocab_size))

    def fit(self, ids):
        ids = np.asarray(ids)
        np.add.at(self.counts, (ids[:-1], ids[1:]), 1)
        return self

    @property
    def probs(self):
        c = self.counts + self.k
        return c / c.sum(1, keepdims=True)

    def loss(self, ids):
        ids = np.asarray(ids)
        p = self.probs[ids[:-1], ids[1:]]
        return float(-np.log(p).mean())

    def sample(self, start_id, n, rng, temperature=1.0):
        out = [start_id]
        P = self.probs
        for _ in range(n):
            out.append(sample_from_logits(np.log(P[out[-1]]), rng, temperature))
        return out


def sample_from_logits(logits, rng, temperature=1.0, top_k=0):
    logits = np.asarray(logits, dtype=np.float64)
    if temperature <= 1e-6:
        return int(np.argmax(logits))
    t = min(float(temperature), 10.0)
    z = logits / t
    if top_k and 0 < top_k < len(z):
        cut = np.sort(z)[-top_k]
        z = np.where(z < cut, -np.inf, z)
    z = z - z.max()
    p = np.exp(z)
    p /= p.sum()
    return int(rng.choice(len(p), p=p))
