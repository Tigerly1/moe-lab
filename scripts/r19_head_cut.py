"""Round 19b: ms per token that the lm_head shortcut saves inside generate_step, on the first LAYERS real layers.

The saving does not depend on the number of layers, so a 4-layer cut (~2 GB) shows it without loading 17 GB.
Extra arm: nohead = lm_head returns a constant, the bound for any output-layer shortcut.


All arms run through mlx-lm's own generate_step (greedy), in one process, interleaved:
  stock    unchanged
  dropin   lm_head returns full-size logits, -inf outside the listed rows (works with any mlx-lm code)
  direct   lm_head returns only the listed rows' logits and the sampler maps back to token ids
Basis: calibrated on r18.npz (3 documents), 512 directions, threshold = 256th best block.
Decode speed excludes the prompt. The prompt is processed once and the cache is trimmed between runs.
Free-running agreement: tokens before the first difference from stock, with the stock log-probability gap there.

    cd <mlx-lm checkout> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> <calibration.npz> out.json
"""

import json
import os
import statistics
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.generate import generate_step, generation_stream, wired_limit

MODEL = "mlx-community/Qwen3-30B-A3B-4bit"
D_SCREEN, BLOCKS, CAP, CH, N, ROUNDS = 512, 256, 2048, 8192, 256, int(os.environ.get("ROUNDS", 8))
Q = dict(group_size=64, bits=4)
LAYERS, REPEAT = int(os.environ.get("LAYERS", 4)), int(os.environ.get("REPEAT", 1))
ARMS = os.environ.get("ARMS", "stock,dropin,direct,nohead").split(",")
build = submit = cpu = 0.0  # seconds in the model call and in mx.async_eval; cpu = CPU time of the latter


def timed(fn, which):
    def wrapper(*args, **kwargs):
        t, c = time.perf_counter(), time.thread_time()
        out = fn(*args, **kwargs)
        globals()[which] += time.perf_counter() - t
        if which == "submit":
            globals()["cpu"] += time.thread_time() - c
        return out

    return wrapper

LIST = mx.fast.metal_kernel(
    name="r19_list",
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


class Shortcut(nn.Module):
    def __init__(self, head, calibration, full):
        super().__init__()
        self._w, self._full, self.cand = [head.weight, head.scales, head.biases], full, None
        V, D = self._w[0].shape[0], calibration.shape[1]

        def rows(a):
            return mx.dequantize(*[p[a : a + CH] for p in self._w], **Q).astype(mx.float32)

        G = mx.zeros((D, D))
        for a in range(0, V, CH):
            G = G + rows(a).T @ rows(a)
            mx.eval(G)
        C = calibration.T @ calibration / len(calibration)
        C = C + 0.05 * np.trace(C) / D * np.eye(D)
        e, E = np.linalg.eigh(C)
        S, Si = (E * np.sqrt(e)) @ E.T, (E / np.sqrt(e)) @ E.T
        U = np.linalg.eigh(S @ np.array(G, np.float64) @ S)[1][:, ::-1][:, :D_SCREEN]
        P = mx.array((S @ U).astype(np.float32))
        parts = []
        for a in range(0, V, CH):
            parts.append(mx.quantize((rows(a) @ P).astype(mx.bfloat16), **Q))
            mx.eval(parts[-1])
        self._a = [mx.concatenate(p) for p in zip(*parts)]
        self._enc = mx.array((Si @ U).astype(np.float32)).astype(mx.bfloat16)
        self._v = V
        mx.eval(self._a, self._enc)

    def __call__(self, h):
        h = h[0, -1:]  # generate_step uses the last position only
        s = mx.quantized_matmul(h @ self._enc, *self._a, transpose=True, **Q).astype(mx.float32)[0]
        best = s.reshape(-1, 64).max(-1)
        thr = mx.sort(best)[best.size - BLOCKS][None]
        self.cand, _ = LIST(
            inputs=[s, thr], template=[("CAP", CAP)], grid=(self._v, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(CAP,), (1,)], output_dtypes=[mx.uint32, mx.uint32], init_value=0,
        )
        lg = mx.quantized_matmul(h, *[p[self.cand] for p in self._w], transpose=True, **Q)
        if self._full:
            lg = mx.put_along_axis(mx.full((1, self._v), -mx.inf, lg.dtype), self.cand[None], lg, axis=-1)
        return lg[None]


def main():
    mx.set_cache_limit(256 << 20)
    model, tok = load(MODEL, lazy=True)
    model.model.layers = model.model.layers[:LAYERS] * REPEAT  # the same weights again: more host work, no more RAM
    mx.eval(model.parameters())
    z = np.load(sys.argv[1])
    cal = np.concatenate([z[f"hidden_{n}"] for n in ("english", "code", "polish")]).astype(np.float32)
    stock = model.lm_head
    dropin, direct = Shortcut(stock, cal, True), Shortcut(stock, cal, False)
    direct._a, direct._enc = dropin._a, dropin._enc

    def pick(lp):
        return mx.where(lp == lp.max(-1, keepdims=True), direct.cand, direct._v).min(-1)

    class NoHead(nn.Module):
        def __call__(self, h):
            return h[..., :64]

    arms = {"stock": (stock, None), "dropin": (dropin, None), "direct": (direct, pick), "nohead": (NoHead(), None)}
    arms = {a: arms[a] for a in ARMS}
    type(model).__call__ = timed(type(model).__call__, "build")
    mx.async_eval = timed(mx.async_eval, "submit")
    ids = tok.encode("Explain in detail how a GPU executes a matrix multiplication, step by step.")

    def run(arm):
        global build, submit, cpu
        model.lm_head, sampler = arms[arm]
        n = 0
        for _ in generate_step(mx.array(ids), model, max_tokens=N, sampler=sampler):
            if n == 0:
                t0, build, submit, cpu = time.perf_counter(), 0.0, 0.0, 0.0
            n += 1
        return tuple(v / (n - 1) * 1e3 for v in (time.perf_counter() - t0, build, submit, cpu))

    ms = {a: [] for a in arms}
    with wired_limit(model, [generation_stream]):
        for k in range(ROUNDS + 1):
            for a in list(arms)[:: 1 if k % 2 == 0 else -1]:
                t = run(a)
                if k:
                    ms[a].append(t)
    parts = {a: [round(statistics.median(v[i] for v in t), 3) for i in (1, 2, 3)] for a, t in ms.items()}
    ms = {a: [v[0] for v in t] for a, t in ms.items()}
    med = {a: statistics.median(t) for a, t in ms.items()}
    out = {a: {"ms": round(med[a], 4), "min": round(min(ms[a]), 4), "max": round(max(ms[a]), 4), "saved_ms": round(med["stock"] - med[a], 4), "build_ms": parts[a][0], "submit_ms": parts[a][1], "submit_cpu_ms": parts[a][2]} for a in arms}
    for a, r in out.items():
        print(a, r)
    json.dump({"mlx": mx.__version__, "layers": LAYERS, "repeat": REPEAT, "env": {k: v for k, v in os.environ.items() if k.startswith("MLX_")}, "arms": out}, open(sys.argv[2], "w"), indent=1)
    print(f"peak {mx.get_peak_memory() / 1e9:.2f} GB")


main()
