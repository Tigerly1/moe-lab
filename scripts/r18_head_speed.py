"""Round 18: time of one greedy step of lm_head, stock vs screen + refine, on the real head and real hidden states.

screen:  s = Q4(W S U_d) (U_d^T S^-1 h), one 4-bit GEMV over d instead of 2048 columns
select:  threshold = the n-th best block maximum of s (blocks of 64 rows); one Metal kernel lists the rows above it
refine:  stock 4-bit rows of the listed tokens, exact logits, argmax
Steps are chained (each input depends on the previous token), as in single-stream decode.

    python r18_head_speed.py <calibration.npz> <heldout.npz> out.json
"""

import glob
import json
import os
import statistics
import sys
import time

import mlx.core as mx
import numpy as np

mx.set_cache_limit(64 << 20)
z = np.load(sys.argv[1])
snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots/*/"))[0]
idx = json.load(open(snap + "model.safetensors.index.json"))["weight_map"]
w = mx.load(snap + idx["lm_head.weight"])
Wq = [w[f"lm_head.{p}"] for p in ("weight", "scales", "biases")]
mx.eval(Wq)
del w
V, D, CH, CAP = Wq[0].shape[0], 2048, 8192, 4096
Q = dict(group_size=64, bits=4)
STEPS, REPS = 64, 7

LIST = mx.fast.metal_kernel(
    name="r18_list",
    input_names=["s", "thr"],
    output_names=["cand", "count"],
    source="""
        uint i = thread_position_in_grid.x;
        if (s[i] >= thr[0]) {
            uint j = atomic_fetch_add_explicit(&count[0], 1, memory_order_relaxed);
            if (j < CAP) atomic_store_explicit(&cand[j], i, memory_order_relaxed);
        }
    """,
    atomic_outputs=True,
)


def rows(a):
    return mx.dequantize(*[p[a : a + CH] for p in Wq], **Q).astype(mx.float32)


H = {n: z[f"hidden_{n}"].astype(np.float32) for n in ("english", "code", "polish")}
z2 = np.load(sys.argv[2])
HELD = {k[7:]: z2[k].astype(np.float32) for k in z2.files if k.startswith("hidden_")}
cal = np.concatenate(list(H.values()))  # 3 x 1024 tokens; tests use other documents
G = mx.zeros((D, D))
for a in range(0, V, CH):
    G = G + rows(a).T @ rows(a)
    mx.eval(G)
C = cal.T @ cal / len(cal)
C = C + 0.05 * np.trace(C) / D * np.eye(D)
e, E = np.linalg.eigh(C)
S, Si = (E * np.sqrt(e)) @ E.T, (E / np.sqrt(e)) @ E.T
U = np.linalg.eigh(S @ np.array(G, np.float64) @ S)[1][:, ::-1]


def stock(h):
    return mx.quantized_matmul(h, *Wq, transpose=True, **Q).argmax(-1), None


def make(d, n):
    P = mx.array((S @ U)[:, :d].astype(np.float32))
    enc = mx.array((Si @ U)[:, :d].astype(np.float32))
    parts = []
    for a in range(0, V, CH):
        parts.append(mx.quantize((rows(a) @ P).astype(mx.bfloat16), **Q))
        mx.eval(parts[-1])
    A = [mx.concatenate(p) for p in zip(*parts)]
    enc = enc.astype(mx.bfloat16)
    mx.eval(A, enc)

    def step(h):
        s = mx.quantized_matmul(h @ enc, *A, transpose=True, **Q).astype(mx.float32)[0]
        best = s.reshape(-1, 64).max(-1)
        thr = mx.sort(best)[best.size - n][None]
        cand, count = LIST(
            inputs=[s, thr], template=[("CAP", CAP)], grid=(V, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(CAP,), (1,)], output_dtypes=[mx.uint32, mx.uint32], init_value=0,
        )
        lg = mx.quantized_matmul(h, *[p[cand] for p in Wq], transpose=True, **Q)
        # bf16 logits tie often; the stock argmax takes the lowest token id, the list is unordered
        return mx.where(lg == lg.max(-1, keepdims=True), cand, V).min(-1), count

    return step


def chain(fn, hs):
    tok, toks, counts = mx.array([0], mx.uint32), [], []
    for i in range(len(hs)):
        h = hs[i : i + 1] + (tok == V).astype(hs.dtype)[:, None]  # waits for the previous token
        tok, c = fn(h)
        toks.append(tok)
        counts.append(c if c is not None else mx.array([0], mx.uint32))
    t = time.perf_counter()
    mx.eval(toks, counts)
    dt = time.perf_counter() - t
    return dt / len(hs) * 1e3, np.array(mx.concatenate(toks)), np.array(mx.concatenate(counts))


test = {n: mx.array(h).astype(mx.bfloat16) for n, h in HELD.items()}
arms = {"stock": stock} | {f"d{d}_n{n}": make(d, n) for d, n in ((256, 512), (256, 1024), (512, 256), (512, 512))}
times = {k: [] for k in arms}
hs = test["english"][:STEPS]
for r in range(REPS + 1):  # interleaved, the first round is warm-up
    for k, fn in arms.items():
        dt = chain(fn, hs)[0]
        if r:
            times[k].append(dt)
base = statistics.median(times["stock"])
truth = {n: np.concatenate([chain(stock, h[a : a + 64])[1] for a in range(0, len(h), 64)]) for n, h in test.items()}
out = []
for k, fn in arms.items():
    r = {"arm": k, "ms": round(statistics.median(times[k]), 4), "min": round(min(times[k]), 4), "max": round(max(times[k]), 4)}
    r["speedup"] = round(base / r["ms"], 2)
    if k != "stock":
        for n, h in test.items():
            res = [chain(fn, h[a : a + 64])[1:] for a in range(0, len(h), 64)]
            got, cnt = (np.concatenate(v) for v in zip(*res))
            r[f"same_{n}"] = f"{int((got == truth[n]).sum())}/{len(got)}"
            r[f"rows_{n}"] = f"median {int(np.median(cnt))} max {int(cnt.max())}"
    out.append(r)
    print(r, flush=True)
json.dump(out, open(sys.argv[3], "w"), indent=1)
print(f"peak {mx.get_peak_memory() / 1e9:.2f} GB")
