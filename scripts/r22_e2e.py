"""Round 22: everything that speeds up one chat, stacked, on the 2.5 GB stand-in of r21_e2e.py.

Arms, interleaved in one process, greedy generate_step, ms per token:
  stock            mlx-lm main
  2053             fused expert kernels (exact)
  exact stack      2053 + the fused router of #2054 + no MB limit per Metal command buffer (exact)
  n.. d..          neuron skipping: share of neurons read from up / from down
  .. +router, .. +limit, .. +head    the same with the router, the raised limit, the lm_head shortcut of round 18

    cd <checkout of mlx-lm#2053> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> <softmax_topk.py of #2054> <r18 calibration.npz> out.json
"""

import contextlib
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.qwen3_moe import Qwen3MoeSparseMoeBlock as Block
from mlx_lm.models.switch_layers import SwitchGLU

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from r21_sparse_kernels import gate_up, sparse_combine, transpose_down

spec = importlib.util.spec_from_file_location("softmax_topk", sys.argv[1])
router = importlib.util.module_from_spec(spec)
spec.loader.exec_module(router)
head = {}
exec((HERE / "r19_head_cut.py").read_text().rsplit("\nmain()", 1)[0], head)  # the Shortcut class

LAYERS, REPEAT, N, ROUNDS = 4, 12, 128, int(os.environ.get("ROUNDS", 6))
PAIRS = [(0.5, 0.5), (0.6, 0.4), (0.5, 0.3)]
pr2053, stock_block, state = SwitchGLU.combine, Block.__call__, {}


def stock(self, x, inds, scores):
    return (self(x, inds) * scores[..., None]).sum(axis=-2)


def record(self, x, inds, scores):
    if x.size == x.shape[-1]:
        a = scores[..., None] * mx.abs(nn.silu(self.gate_proj(x[..., None, None, :], inds)[..., 0, :])).astype(mx.float32)
        h = mx.abs(gate_up(self, x, inds, scores, mx.zeros(1)).astype(mx.float32))
        state["a"].setdefault(id(self), []).append((a.flatten(), h.flatten()))
    return stock(self, x, inds, scores)


def sparse(pair):
    def combine(self, x, inds, scores):
        if x.size != x.shape[-1]:
            return stock(self, x, inds, scores)
        thr, thr2 = state["thr"][id(self)][pair]
        if "kept" in state:
            h = gate_up(self, x, inds, scores, thr)
            state["kept"].append(mx.stack([(h != 0).mean(), (mx.abs(h.astype(mx.float32)) > thr2).mean()]))
        return sparse_combine(self, state["t"][id(self)], thr, x, inds, scores, thr2)

    return combine


def fused_router_block(self, x):
    if x.size != x.shape[-1]:
        return stock_block(self, x)
    inds, scores = router.softmax_topk(self.gate(x), top_k=self.top_k, normalize=True)
    return self.switch_mlp.combine(x, inds, scores).astype(x.dtype)


def main():
    mx.set_cache_limit(256 << 20)
    model, tok = load("mlx-community/Qwen3-30B-A3B-4bit", lazy=True)
    glus = [layer.mlp.switch_mlp for layer in model.model.layers[:LAYERS]]
    model.model.layers = model.model.layers[:LAYERS] * REPEAT
    mx.eval(model.parameters())
    z = np.load(sys.argv[2])
    cal = np.concatenate([z[f"hidden_{n}"] for n in ("english", "code", "polish")]).astype(np.float32)
    heads = {False: model.lm_head, True: head["Shortcut"](model.lm_head, cal, True)}
    ids = mx.array(tok.encode("Explain in detail how a GPU executes a matrix multiplication, step by step."))

    def run(combine, router=False, limit=False, short=False, n=N):
        SwitchGLU.combine, Block.__call__ = combine, fused_router_block if router else stock_block
        model.lm_head, k = heads[short], 0
        with mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER=100000) if limit else contextlib.nullcontext():
            for _ in generate_step(ids, model, max_tokens=n):
                t0 = time.perf_counter() if k == 0 else t0
                k += 1
            return (time.perf_counter() - t0) / (k - 1) * 1e3

    state.update(t={id(g): transpose_down(g.down_proj) for g in glus}, a={}, thr={})
    run(record, n=24)
    for k, v in state["a"].items():
        a, h = [mx.concatenate(c) for c in zip(*v)]
        sa, state["thr"][k] = mx.sort(a), {}
        for n, d in PAIRS:
            tn = sa[int((1 - n) * a.size)]
            sh = mx.sort(mx.where(a >= tn, h, 0))
            state["thr"][k][n, d] = tn[None], sh[int((1 - d) * a.size)][None] if d < n else mx.zeros(1)
        mx.eval(state["thr"][k])
    state["a"] = {}
    kept = {}
    for p in PAIRS:
        state["kept"] = []
        run(sparse(p), n=24)
        kept[p] = [round(v, 3) for v in mx.stack(state["kept"]).mean(0).tolist()]
    del state["kept"]
    print("read from up / down:", kept)
    s = sparse((0.6, 0.4))
    arms = {
        "stock": (stock,), "2053": (pr2053,), "exact stack": (pr2053, True, True),
        "n.5": (sparse((0.5, 0.5)),), "n.6 d.4": (s,), "n.5 d.3": (sparse((0.5, 0.3)),),
        "n.6 d.4 +router": (s, True), "n.6 d.4 +router +limit": (s, True, True), "n.6 d.4 +router +limit +head": (s, True, True, True),
    }
    ms = {a: [] for a in arms}
    with wired_limit(model, [generation_stream]):
        for r in range(ROUNDS + 1):
            for a in list(arms)[:: 1 if r % 2 else -1]:
                t = run(*arms[a])
                if r:
                    ms[a].append(t)
    med = {a: statistics.median(t) for a, t in ms.items()}
    out = {a: {"ms": round(med[a], 3), "min": round(min(ms[a]), 3), "max": round(max(ms[a]), 3), "vs_stock": round(med["stock"] / med[a], 3), "vs_2053": round(med["2053"] / med[a], 3)} for a in arms}
    for a, r in out.items():
        print(f"{a:30s}", r)
    json.dump({"mlx": mx.__version__, "tokens": N, "read_up_down": {str(k): v for k, v in kept.items()}, "arms": out}, open(sys.argv[3], "w"), indent=1)
    print(f"peak {mx.get_peak_memory() / 1e9:.2f} GB")


main()
