"""Decoder-only Transformer in NumPy with hand-written forward and backward passes.

Shapes: B batch, T time (<= block_size), D d_model, H heads, hd = D/H, V vocab.
Block (pre-LN):  x = x + Attn(LN1(x));  x = x + MLP(LN2(x))
"""
import numpy as np

EPS = 1e-5
GELU_C = np.sqrt(2.0 / np.pi)


def init_params(cfg, seed=0, dtype=np.float32):
    rng = np.random.default_rng(seed)
    V, D, T, L = cfg["vocab_size"], cfg["d_model"], cfg["block_size"], cfg["n_layer"]
    F = cfg.get("mlp_mult", 4) * D
    std = 0.02
    proj_std = 0.02 / np.sqrt(2 * L)
    p = {
        "tok_emb": rng.normal(0, std, (V, D)),
        "pos_emb": rng.normal(0, std, (T, D)),
        "lnf_g": np.ones(D), "lnf_b": np.zeros(D),
        "W_out": rng.normal(0, std, (D, V)), "b_out": np.zeros(V),
    }
    for l in range(L):
        p.update({
            "l%d_ln1_g" % l: np.ones(D), "l%d_ln1_b" % l: np.zeros(D),
            "l%d_Wqkv" % l: rng.normal(0, std, (D, 3 * D)), "l%d_bqkv" % l: np.zeros(3 * D),
            "l%d_Wo" % l: rng.normal(0, proj_std, (D, D)), "l%d_bo" % l: np.zeros(D),
            "l%d_ln2_g" % l: np.ones(D), "l%d_ln2_b" % l: np.zeros(D),
            "l%d_W1" % l: rng.normal(0, std, (D, F)), "l%d_b1" % l: np.zeros(F),
            "l%d_W2" % l: rng.normal(0, proj_std, (F, D)), "l%d_b2" % l: np.zeros(D),
        })
    return {k: v.astype(dtype) for k, v in p.items()}


def count_params(params):
    return int(sum(v.size for v in params.values()))


def param_groups(params, cfg):
    """Parameter counts per component (used by the architecture explorer)."""
    g = {"embeddings": params["tok_emb"].size + params["pos_emb"].size, "attention": 0, "mlp": 0,
         "layernorm": params["lnf_g"].size * 2, "output": params["W_out"].size + params["b_out"].size}
    for l in range(cfg["n_layer"]):
        g["attention"] += sum(params["l%d_%s" % (l, n)].size for n in ("Wqkv", "bqkv", "Wo", "bo"))
        g["mlp"] += sum(params["l%d_%s" % (l, n)].size for n in ("W1", "b1", "W2", "b2"))
        g["layernorm"] += sum(params["l%d_%s" % (l, n)].size for n in ("ln1_g", "ln1_b", "ln2_g", "ln2_b"))
    return {k: int(v) for k, v in g.items()}


# ---------- primitive layers ----------

def ln_fwd(x, g, b):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + EPS)
    xhat = (x - mu) * rstd
    return xhat * g + b, (xhat, rstd, g)


def ln_bwd(dy, cache):
    xhat, rstd, g = cache
    dg = (dy * xhat).reshape(-1, xhat.shape[-1]).sum(0)
    db = dy.reshape(-1, dy.shape[-1]).sum(0)
    dxhat = dy * g
    N = xhat.shape[-1]
    dx = rstd / N * (N * dxhat - dxhat.sum(-1, keepdims=True) - xhat * (dxhat * xhat).sum(-1, keepdims=True))
    return dx, dg, db


def gelu_fwd(x):
    t = np.tanh(GELU_C * (x + 0.044715 * x ** 3))
    return 0.5 * x * (1 + t), (x, t)


def gelu_bwd(dy, cache):
    x, t = cache
    dt = (1 - t * t) * GELU_C * (1 + 3 * 0.044715 * x * x)
    return dy * (0.5 * (1 + t) + 0.5 * x * dt)


def softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis, keepdims=True)


def attn_fwd(x, Wqkv, bqkv, Wo, bo, H):
    B, T, D = x.shape
    hd = D // H
    qkv = x @ Wqkv + bqkv                                   # (B,T,3D)
    q, k, v = np.split(qkv, 3, axis=-1)
    sh = lambda a: a.reshape(B, T, H, hd).transpose(0, 2, 1, 3)  # (B,H,T,hd)
    q, k, v = sh(q), sh(k), sh(v)
    scale = 1.0 / np.sqrt(hd)
    S = (q @ k.transpose(0, 1, 3, 2)) * scale               # (B,H,T,T)
    mask = np.triu(np.ones((T, T), dtype=bool), 1)          # True = future position
    S = np.where(mask, -1e9, S)
    P = softmax(S)
    o = P @ v                                               # (B,H,T,hd)
    om = o.transpose(0, 2, 1, 3).reshape(B, T, D)
    y = om @ Wo + bo
    return y, (x, q, k, v, P, om, Wqkv, Wo, scale, H)


def attn_bwd(dy, cache):
    x, q, k, v, P, om, Wqkv, Wo, scale, H = cache
    B, T, D = x.shape
    hd = D // H
    dWo = om.reshape(-1, D).T @ dy.reshape(-1, D)
    dbo = dy.reshape(-1, D).sum(0)
    dom = dy @ Wo.T
    do = dom.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
    dP = do @ v.transpose(0, 1, 3, 2)
    dv = P.transpose(0, 1, 3, 2) @ do
    dS = P * (dP - (dP * P).sum(-1, keepdims=True))        # softmax backward (masked entries have P=0)
    dS = dS * scale
    dq = dS @ k
    dk = dS.transpose(0, 1, 3, 2) @ q
    un = lambda a: a.transpose(0, 2, 1, 3).reshape(B, T, D)
    dqkv = np.concatenate([un(dq), un(dk), un(dv)], axis=-1)
    dWqkv = x.reshape(-1, D).T @ dqkv.reshape(-1, 3 * D)
    dbqkv = dqkv.reshape(-1, 3 * D).sum(0)
    dx = dqkv @ Wqkv.T
    return dx, dWqkv, dbqkv, dWo, dbo


# ---------- full model ----------

def forward(params, cfg, idx, targets=None, keep_attn=False):
    """Returns (logits, loss, cache). cache['attn'] holds per-layer (B,H,T,T) attention if keep_attn."""
    B, T = idx.shape
    H, L = cfg["n_head"], cfg["n_layer"]
    x = params["tok_emb"][idx] + params["pos_emb"][:T]
    caches, attn = [], []
    for l in range(L):
        p = lambda n: params["l%d_%s" % (l, n)]
        h1, c_ln1 = ln_fwd(x, p("ln1_g"), p("ln1_b"))
        a, c_att = attn_fwd(h1, p("Wqkv"), p("bqkv"), p("Wo"), p("bo"), H)
        x = x + a
        h2, c_ln2 = ln_fwd(x, p("ln2_g"), p("ln2_b"))
        u = h2 @ p("W1") + p("b1")
        gu, c_gelu = gelu_fwd(u)
        m = gu @ p("W2") + p("b2")
        x = x + m
        caches.append((c_ln1, c_att, c_ln2, h2, gu, c_gelu))
        if keep_attn:
            attn.append(c_att[4])
    hf, c_lnf = ln_fwd(x, params["lnf_g"], params["lnf_b"])
    logits = hf @ params["W_out"] + params["b_out"]
    cache = {"idx": idx, "layers": caches, "lnf": c_lnf, "hf": hf, "attn": attn}
    loss = None
    if targets is not None:
        probs = softmax(logits)
        n = B * T
        loss = float(-np.log(probs.reshape(n, -1)[np.arange(n), targets.reshape(-1)] + 1e-12).mean())
        cache["probs"], cache["targets"] = probs, targets
    return logits, loss, cache


def backward(params, cfg, cache):
    """Gradients of the mean cross-entropy loss w.r.t. every parameter."""
    idx, probs, targets = cache["idx"], cache["probs"], cache["targets"]
    B, T = idx.shape
    D = cfg["d_model"]
    grads = {}
    dlogits = probs.copy()
    dlogits.reshape(B * T, -1)[np.arange(B * T), targets.reshape(-1)] -= 1
    dlogits /= B * T
    hf = cache["hf"]
    grads["W_out"] = hf.reshape(-1, D).T @ dlogits.reshape(B * T, -1)
    grads["b_out"] = dlogits.reshape(B * T, -1).sum(0)
    dx, grads["lnf_g"], grads["lnf_b"] = ln_bwd(dlogits @ params["W_out"].T, cache["lnf"])
    for l in reversed(range(cfg["n_layer"])):
        pre = "l%d_" % l
        c_ln1, c_att, c_ln2, h2, gu, c_gelu = cache["layers"][l]
        # MLP branch
        dm = dx
        grads[pre + "W2"] = gu.reshape(-1, gu.shape[-1]).T @ dm.reshape(-1, D)
        grads[pre + "b2"] = dm.reshape(-1, D).sum(0)
        du = gelu_bwd(dm @ params[pre + "W2"].T, c_gelu)
        grads[pre + "W1"] = h2.reshape(-1, D).T @ du.reshape(-1, du.shape[-1])
        grads[pre + "b1"] = du.reshape(-1, du.shape[-1]).sum(0)
        dh2, grads[pre + "ln2_g"], grads[pre + "ln2_b"] = ln_bwd(du @ params[pre + "W1"].T, c_ln2)
        dx = dx + dh2
        # attention branch
        dh1, grads[pre + "Wqkv"], grads[pre + "bqkv"], grads[pre + "Wo"], grads[pre + "bo"] = attn_bwd(dx, c_att)
        dx1, grads[pre + "ln1_g"], grads[pre + "ln1_b"] = ln_bwd(dh1, c_ln1)
        dx = dx + dx1
    grads["pos_emb"] = np.zeros_like(params["pos_emb"])
    grads["pos_emb"][:T] = dx.sum(0)
    grads["tok_emb"] = np.zeros_like(params["tok_emb"])
    np.add.at(grads["tok_emb"], idx.reshape(-1), dx.reshape(-1, D))
    return {k: grads[k].astype(params[k].dtype) for k in params}


def generate(params, cfg, ids, n, rng, temperature=1.0, top_k=0):
    from .bigram import sample_from_logits
    ids = list(ids) or [0]
    for _ in range(n):
        ctx = np.array([ids[-cfg["block_size"]:]])
        logits, _, _ = forward(params, cfg, ctx)
        ids.append(sample_from_logits(logits[0, -1], rng, temperature, top_k))
    return ids


def save_checkpoint(path, params, cfg, step):
    import json
    np.savez(path, __config__=np.array(json.dumps(cfg)), __step__=np.array(step), **params)


def load_checkpoint(path):
    import json
    z = np.load(path)
    cfg = json.loads(str(z["__config__"]))
    params = {k: z[k] for k in z.files if not k.startswith("__")}
    return params, cfg, int(z["__step__"])
