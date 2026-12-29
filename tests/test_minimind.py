import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minimind import data as D  # noqa: E402
from minimind.bigram import Bigram, sample_from_logits  # noqa: E402
from minimind.model import (init_params, forward, backward, softmax, generate,  # noqa: E402
                            save_checkpoint, load_checkpoint, count_params)
from minimind.optim import AdamW, clip_grads  # noqa: E402
from minimind.tokenizer import CharTokenizer  # noqa: E402

TEXT = "hello world. the rover found ice.\n" * 20
CFG = dict(vocab_size=0, d_model=16, n_head=2, n_layer=2, block_size=8, mlp_mult=4)


def tiny():
    tok = CharTokenizer.from_text(TEXT)
    cfg = dict(CFG, vocab_size=tok.vocab_size)
    return tok, cfg


class TestTokenizer(unittest.TestCase):
    def test_round_trip(self):
        tok, _ = tiny()
        self.assertEqual(tok.decode(tok.encode("the rover")), "the rover")

    def test_unk(self):
        tok, _ = tiny()
        self.assertEqual(tok.itos[0], "<unk>")
        ids = tok.encode("hZ")
        self.assertEqual(ids[1], 0)
        self.assertEqual(tok.unknown_chars("hZq"), ["Z", "q"])
        self.assertEqual(tok.vocab_size, len(set(TEXT)) + 1)

    def test_json(self):
        tok, _ = tiny()
        tok2 = CharTokenizer.from_json(tok.to_json())
        self.assertEqual(tok.itos, tok2.itos)


class TestData(unittest.TestCase):
    def test_split_disjoint(self):
        ids = np.arange(1000)
        tr, va = D.split(ids)
        self.assertEqual(len(tr), 900)
        self.assertEqual(len(va), 100)
        self.assertFalse(set(tr.tolist()) & set(va.tolist()))

    def test_batch_seeded(self):
        ids = np.arange(500)
        x1, y1 = D.get_batch(ids, 4, 8, np.random.default_rng(3))
        x2, _ = D.get_batch(ids, 4, 8, np.random.default_rng(3))
        self.assertTrue((x1 == x2).all())
        self.assertTrue((y1[:, :-1] == x1[:, 1:]).all())

    def test_validation(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
            f.write(b"\xff\xfe bad" * 400)
        with self.assertRaises(ValueError):
            D.load_corpus(f.name)
        with self.assertRaises(ValueError):
            D.load_corpus(f.name, max_bytes=10)
        os.unlink(f.name)


class TestHeldOut(unittest.TestCase):
    def test_document_split_is_disjoint_and_covers_all(self):
        import importlib.util
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        spec = importlib.util.spec_from_file_location("make_corpus", os.path.join(here, "data", "make_corpus.py"))
        mc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mc)
        docs = mc.documents()
        self.assertGreater(sum(len(d) for d in docs), 38000)  # >= ~40 KB hand-written
        tr, va = mc.split_docs(docs)
        self.assertEqual(len(tr) + len(va), len(docs))
        self.assertTrue(len(va) >= 15)
        self.assertFalse(set(tr) & set(va))  # no paragraph appears on both sides
        for d in va:  # held-out paragraphs never appear inside the training file
            self.assertNotIn(d[:80], "\n".join(tr))

    def test_load_train_val_uses_heldout_file(self):
        with tempfile.TemporaryDirectory() as td:
            big = TEXT * 2
            with open(os.path.join(td, "corpus.txt"), "w") as f:
                f.write(big)
            tr, va, mode = D.load_train_val(os.path.join(td, "corpus.txt"))
            self.assertEqual(mode, "contiguous")
            self.assertEqual(tr + va, big)
            with open(os.path.join(td, "val.txt"), "w") as f:
                f.write("a held out paragraph.")
            tr, va, mode = D.load_train_val(os.path.join(td, "corpus.txt"))
            self.assertEqual((tr, va, mode), (big, "a held out paragraph.", "held-out documents"))

    def test_eval_windows_are_shifted_and_non_overlapping(self):
        ids = np.arange(50)
        x, y = D.eval_windows(ids, 8)
        self.assertEqual(x.shape, (6, 8))
        np.testing.assert_array_equal(y, x + 1)
        np.testing.assert_array_equal(x[1], np.arange(8, 16))


class TestModel(unittest.TestCase):
    def setUp(self):
        self.tok, self.cfg = tiny()
        self.p = init_params(self.cfg, seed=0, dtype=np.float64)
        self.x = np.array([self.tok.encode("the rove"), self.tok.encode("hello wo")])
        self.y = np.array([self.tok.encode("he rover"), self.tok.encode("ello wor")])

    def test_shapes_and_finite_loss(self):
        logits, loss, cache = forward(self.p, self.cfg, self.x, self.y, keep_attn=True)
        self.assertEqual(logits.shape, (2, 8, self.cfg["vocab_size"]))
        self.assertEqual(cache["attn"][0].shape, (2, 2, 8, 8))
        self.assertTrue(np.isfinite(loss))
        self.assertAlmostEqual(loss, np.log(self.cfg["vocab_size"]), delta=0.3)

    def test_softmax_sums_to_one(self):
        p = softmax(np.random.default_rng(0).normal(0, 50, (5, 7)))
        np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-12)
        _, _, cache = forward(self.p, self.cfg, self.x, keep_attn=True)
        np.testing.assert_allclose(cache["attn"][1].sum(-1), 1.0, atol=1e-9)

    def test_causal_mask_no_future_leak(self):
        a, _, c = forward(self.p, self.cfg, self.x, keep_attn=True)
        x2 = self.x.copy()
        x2[:, 5] = (x2[:, 5] + 1) % self.cfg["vocab_size"]
        b, _, _ = forward(self.p, self.cfg, x2)
        np.testing.assert_allclose(a[:, :5], b[:, :5], atol=1e-12)
        self.assertFalse(np.allclose(a[:, 5:], b[:, 5:]))
        self.assertTrue(np.all(np.triu(c["attn"][0][0, 0], 1) < 1e-12))

    def test_numerical_gradient_check(self):
        rng = np.random.default_rng(1)
        p = {k: v + rng.normal(0, 0.2, v.shape) for k, v in self.p.items()}
        _, _, cache = forward(p, self.cfg, self.x, self.y)
        g = backward(p, self.cfg, cache)
        worst = 0.0
        for k in p:
            for _ in range(3):
                i = tuple(rng.integers(0, s) for s in p[k].shape)
                o = p[k][i]
                p[k][i] = o + 1e-5
                lp = forward(p, self.cfg, self.x, self.y)[1]
                p[k][i] = o - 1e-5
                lm = forward(p, self.cfg, self.x, self.y)[1]
                p[k][i] = o
                num = (lp - lm) / 2e-5
                rel = abs(num - g[k][i]) / max(1e-7, abs(num) + abs(g[k][i]))
                worst = max(worst, rel)
        self.assertLess(worst, 1e-4)

    def test_training_step_changes_params(self):
        p = {k: v.copy() for k, v in self.p.items()}
        opt = AdamW(p, lr=1e-2)
        _, _, c = forward(p, self.cfg, self.x, self.y)
        g = backward(p, self.cfg, c)
        clip_grads(g, 1.0)
        opt.step(p, g)
        changed = sum(not np.allclose(p[k], self.p[k]) for k in p)
        self.assertGreater(changed, len(p) * 0.9)

    def test_clip(self):
        g = {"a": np.full(4, 10.0)}
        n = clip_grads(g, 1.0)
        self.assertAlmostEqual(n, 20.0)
        self.assertAlmostEqual(float(np.linalg.norm(g["a"])), 1.0, places=5)

    def test_tiny_dataset_overfits(self):
        cfg = self.cfg
        p = init_params(cfg, seed=0)
        opt = AdamW(p, lr=1e-2, weight_decay=0.0)
        ids = np.array(self.tok.encode(TEXT))
        rng = np.random.default_rng(0)
        first = None
        for _ in range(250):
            x, y = D.get_batch(ids, 8, 8, rng)
            _, loss, c = forward(p, cfg, x, y)
            first = first if first is not None else loss
            opt.step(p, backward(p, cfg, c))
        self.assertLess(loss, 0.5 * first)
        self.assertLess(loss, 0.8)

    def test_seeded_init_reproducible(self):
        a = init_params(self.cfg, seed=5)
        b = init_params(self.cfg, seed=5)
        c = init_params(self.cfg, seed=6)
        self.assertTrue(all(np.array_equal(a[k], b[k]) for k in a))
        self.assertFalse(np.array_equal(a["tok_emb"], c["tok_emb"]))
        self.assertEqual(count_params(a), sum(v.size for v in a.values()))

    def test_checkpoint_round_trip(self):
        p = init_params(self.cfg, seed=2)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.npz")
            save_checkpoint(path, p, self.cfg, 42)
            q, cfg, step = load_checkpoint(path)
        self.assertEqual(step, 42)
        self.assertEqual(cfg, self.cfg)
        np.testing.assert_array_equal(forward(p, self.cfg, self.x)[0], forward(q, cfg, self.x)[0])

    def test_generate_length_and_context(self):
        ids = generate(self.p, self.cfg, self.tok.encode("hel"), 20, np.random.default_rng(0))
        self.assertEqual(len(ids), 23)  # longer than block_size: context is cropped

    def test_extreme_temperatures(self):
        rng = np.random.default_rng(0)
        logits = np.array([1.0, 3.0, 2.0])
        self.assertEqual(sample_from_logits(logits, rng, 0.0), 1)
        self.assertEqual(sample_from_logits(logits, rng, -5), 1)
        for _ in range(20):
            self.assertIn(sample_from_logits(logits, rng, 1e6), (0, 1, 2))
        self.assertEqual(sample_from_logits(logits, rng, 1.0, top_k=1), 1)


class TestBigram(unittest.TestCase):
    def test_bigram_learns(self):
        tok, _ = tiny()
        ids = tok.encode(TEXT)
        b = Bigram(tok.vocab_size, k=0.1).fit(ids)
        np.testing.assert_allclose(b.probs.sum(1), 1.0)
        self.assertLess(b.loss(ids), np.log(tok.vocab_size))
        self.assertEqual(len(b.sample(ids[0], 10, np.random.default_rng(0))), 11)


if __name__ == "__main__":
    unittest.main()
