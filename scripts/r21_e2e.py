"""Round 21: ms per token of the sparse expert kernels inside generate_step, on a 2.5 GB stand-in.

The stand-in is the first 4 real layers of Qwen3-30B-A3B-4bit repeated 12 times (same time per token as the full
model, no 17 GB load). Its text is meaningless, so thresholds are calibrated on the stand-in itself to get the
wanted kept share; quality comes from r21_neuron_quality.py. Arms, interleaved in one process, greedy, one chat:
  stock      SwitchGLU as in mlx-lm main
  pr2053     the fused kernels of mlx-lm#2053
  f=...      r21_sparse_kernels with that share of neurons kept
  f=... o=.. the same, and o_proj reads only that share of its 4096 inputs

    cd <checkout of mlx-lm#2053> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> out.json
"""

import json
import os
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.switch_layers import SwitchGLU

sys.path.insert(0, str(Path(__file__).parent))
from r21_sparse_kernels import gate_up, sparse_combine, sparse_linear, transpose_down, transpose_linear

LAYERS, REPEAT, N = 4, 12, 128
ROUNDS = int(os.environ.get("ROUNDS", 6))
SHARES = [float(f) for f in os.environ.get("SHARES", "0.7,0.5,0.35").split(",")]
OSHARES = {f"f={f} o={o}": (f, o) for f, o in ((0.7, 0.7), (0.5, 0.5)) if f in SHARES}
IDX = mx.arange(4, dtype=mx.uint32)
pr2053, state = SwitchGLU.combine, {}


class OProj(nn.Module):
    """o_proj with an optional input threshold (one token only)."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self._t, self._thr, self._seen = inner, transpose_linear(inner, 4), {}, []

    def __call__(self, x):
        o = state.get("o")
        if o is None or x.size != x.shape[-1]:
            return self.inner(x)
        if o == "record":
            self._seen.append(mx.abs(x.astype(mx.float32)).flatten())
            return self.inner(x)
        return sparse_linear(self._t, self._thr[o], x, IDX)


def stock(self, x, inds, scores):
    return (self(x, inds) * scores[..., None]).sum(axis=-2)


def record(self, x, inds, scores):
    g = self.gate_proj(x[..., None, None, :], inds)[..., 0, :]
    state["a"].setdefault(id(self), []).append((scores[..., None] * mx.abs(nn.silu(g)).astype(mx.float32)).flatten())
    return pr2053(self, x, inds, scores)


def sparse(f, count=False):
    def combine(self, x, inds, scores):
        if x.size != x.shape[-1]:
            return stock(self, x, inds, scores)
        t, thr = state["t"][id(self)], state["thr"][id(self)][f]
        if count:
            state["kept"].append((gate_up(self, x, inds, scores, thr) != 0).mean())
        return sparse_combine(self, t, thr, x, inds, scores)

    return combine


def main():
    mx.set_cache_limit(256 << 20)
    model, tok = load("mlx-community/Qwen3-30B-A3B-4bit", lazy=True)
    for layer in model.model.layers[:LAYERS]:
        layer.self_attn.o_proj = OProj(layer.self_attn.o_proj)
    oprojs = [layer.self_attn.o_proj for layer in model.model.layers[:LAYERS]]
    glus = [layer.mlp.switch_mlp for layer in model.model.layers[:LAYERS]]
    model.model.layers = model.model.layers[:LAYERS] * REPEAT
    mx.eval(model.parameters())
    ids = mx.array(tok.encode("Explain in detail how a GPU executes a matrix multiplication, step by step."))

    def run(combine, n=N, o=None):
        SwitchGLU.combine, state["o"], k = combine, o, 0
        for _ in generate_step(ids, model, max_tokens=n):
            t0 = time.perf_counter() if k == 0 else t0
            k += 1
        return (time.perf_counter() - t0) / (k - 1) * 1e3

    state.update(t={id(g): transpose_down(g.down_proj) for g in glus}, a={}, thr={}, kept=[])

    def rec(self, x, inds, scores):
        return record(self, x, inds, scores) if x.size == x.shape[-1] else stock(self, x, inds, scores)

    run(rec, 24, "record")
    for m in oprojs:
        a = mx.sort(mx.concatenate(m._seen))
        m._thr, m._seen = {o: a[int((1 - o) * a.size)][None] for _, o in OSHARES.values()}, []
        mx.eval(m._thr)
    for k, v in state["a"].items():
        a = mx.sort(mx.concatenate(v))
        state["thr"][k] = {f: a[int((1 - f) * a.size)][None] if f < 1 else mx.zeros(1) for f in SHARES}
        mx.eval(state["thr"][k])
    state["a"] = {}
    arms, kept = {"stock": stock, "pr2053": pr2053}, {}
    for f in SHARES:
        state["kept"] = []
        run(sparse(f, count=True), 24)
        kept[f"f={f}"] = round(mx.stack(state["kept"]).mean().item(), 3)
        arms[f"f={f}"] = sparse(f)
    state["kept"] = []
    arms = {a: (c, None) for a, c in arms.items()} | {a: (sparse(f), o) for a, (f, o) in OSHARES.items()}
    ms = {a: [] for a in arms}
    with wired_limit(model, [generation_stream]):
        for r in range(ROUNDS + 1):
            for a in list(arms)[:: 1 if r % 2 else -1]:
                t = run(arms[a][0], o=arms[a][1])
                if r:
                    ms[a].append(t)
    med = {a: statistics.median(t) for a, t in ms.items()}
    out = {a: {"ms": round(med[a], 3), "min": round(min(ms[a]), 3), "max": round(max(ms[a]), 3), "vs_stock": round(med["stock"] / med[a], 3),
               "vs_pr2053": round(med["pr2053"] / med[a], 3), "kept": kept.get(a)} for a in arms}
    for a, r in out.items():
        print(f"{a:12s}", r)
    json.dump({"mlx": mx.__version__, "layers": LAYERS, "repeat": REPEAT, "tokens": N, "arms": out}, open(sys.argv[1], "w"), indent=1)
    print(f"peak {mx.get_peak_memory() / 1e9:.2f} GB")


main()
