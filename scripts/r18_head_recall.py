"""Round 18: can a cheap low-rank pass pick the rows of lm_head that matter, so that only those rows are read?

screen:  s = Q4(W V_d) (V_d^T h)          V_d: d directions, W V_d stored in 4 bits
refine:  exact stock logits of the rows with the best s
Measured on real hidden states (r18_collect.py): is the true argmax / top-10 among the best-n rows of s?
Bases: "svd" = top singular directions of W; "cov" = the same weighted by the hidden-state covariance of a
calibration text (never used for testing).

    python r18_head_recall.py <r18.npz> out.json
"""

import glob
import json
import os
import sys

import mlx.core as mx
import numpy as np

mx.set_cache_limit(64 << 20)
STEP = 64  # tokens per pass over the whole vocabulary: 64 x 151936 fp32 logits = 39 MB
z = np.load(sys.argv[1])
snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots/*/"))[0]
idx = json.load(open(snap + "model.safetensors.index.json"))["weight_map"]
w = mx.load(snap + idx["lm_head.weight"])
Wq = [w[f"lm_head.{p}"] for p in ("weight", "scales", "biases")]
del w
V, D = Wq[0].shape[0], 2048
Q = dict(group_size=64, bits=4)


def rows(a, b):
    return mx.dequantize(*[p[a:b] for p in Wq], **Q).astype(mx.float32)


CH = 8192
G = mx.zeros((D, D))
for a in range(0, V, CH):
    r = rows(a, a + CH)
    G = G + r.T @ r
    mx.eval(G)
G = np.array(G, np.float64)

H = {n: z[f"hidden_{n}"].astype(np.float32) for n in ("english", "code", "polish")}
# "cov" calibrates on English only; "mix" on 256 tokens of each text. Tests always use tokens 512+ of each text.
CAL = {"cov": H["english"][:512], "mix": np.concatenate([h[:256] for h in H.values()])}
test = {n: h[512:] for n, h in H.items()}

# sanity: the streamed forward pass is a working language model
res = {"sanity": {}, "recall": []}
for n, h in H.items():
    nll, hit = [], []
    for a in range(0, len(h) - 1, STEP):
        t = mx.array(z[f"tokens_{n}"][a + 1 : a + 1 + STEP])
        lg = mx.quantized_matmul(mx.array(h[a : a + len(t)]), *Wq, transpose=True, **Q)
        nll += (mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, t[:, None], axis=-1)[:, 0]).tolist()
        hit += (lg.argmax(-1) == t).tolist()
    res["sanity"][n] = {"nll": round(float(np.mean(nll)), 3), "top1_acc": round(float(np.mean(hit)), 3)}
print(res["sanity"])


def basis(kind):
    if kind == "svd":
        lam, U = np.linalg.eigh(G)
        U = U[:, ::-1]
        return U, U  # encode h with U, rows with U
    C = CAL[kind].T @ CAL[kind] / len(CAL[kind])
    C = C + 0.05 * np.trace(C) / D * np.eye(D)
    e, E = np.linalg.eigh(C)
    S, Si = (E * np.sqrt(e)) @ E.T, (E / np.sqrt(e)) @ E.T
    _, U = np.linalg.eigh(S @ G @ S)
    U = U[:, ::-1]
    return Si @ U, S @ U  # h -> (Si U)^T h, rows -> W S U


truth = {}
for n, h in test.items():
    out = []
    for a in range(0, len(h), STEP):
        lg = mx.quantized_matmul(mx.array(h[a : a + STEP]), *Wq, transpose=True, **Q)
        top = mx.argpartition(-lg, 10, axis=-1)[:, :10]
        order = mx.argsort(-mx.take_along_axis(lg, top, -1), axis=-1)
        out.append(mx.take_along_axis(top, order, -1))
        mx.eval(out[-1])
    truth[n] = mx.concatenate(out)

for kind in ("svd", "cov", "mix"):
    Uh, Uw = basis(kind)
    for d in (128, 256, 512):
        P = mx.array(Uw[:, :d].astype(np.float32))
        parts = []
        for a in range(0, V, CH):
            parts.append(mx.quantize((rows(a, a + CH) @ P).astype(mx.float16), **Q))
            mx.eval(parts[-1])
        Aq = [mx.concatenate(p) for p in zip(*parts)]
        mx.eval(Aq)
        del parts
        for n, h in test.items():
            rank, inblock = [], []
            for a in range(0, len(h), STEP):
                t = truth[n][a : a + STEP]
                x = mx.array(h[a : a + STEP]) @ mx.array(Uh[:, :d].astype(np.float32))
                s = mx.quantized_matmul(x, *Aq, transpose=True, **Q)
                st = mx.take_along_axis(s, t, -1)
                r = [(s > st[:, i : i + 1]).sum(-1) for i in range(10)]  # rows ranked above the true one
                mx.eval(r)
                bm = s.reshape(len(t), -1, 64).max(-1)  # best of each block of 64 consecutive rows
                rank.append(np.stack([np.array(v) for v in r], -1))
                inblock.append(np.array(st >= mx.take_along_axis(bm, t // 64, -1)))
            rank, inblock = np.concatenate(rank), np.concatenate(inblock)
            r = dict(basis=kind, d=d, text=n, tokens=len(h))
            for m in (256, 1024, 4096):
                r[f"top1_in_{m}"] = round(float((rank[:, 0] < m).mean()), 4)
                r[f"top10_in_{m}"] = round(float((rank < m).mean()), 4)
            r["top1_block64"] = round(float(inblock[:, 0].mean()), 4)
            r["top10_block64"] = round(float(inblock.mean()), 4)
            res["recall"].append(r)
            print(" ".join(f"{k}={v}" for k, v in r.items()), flush=True)
print(f"peak {mx.get_peak_memory() / 1e9:.2f} GB")
json.dump(res, open(sys.argv[2], "w"), indent=1)
