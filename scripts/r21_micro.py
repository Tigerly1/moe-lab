"""Round 21: the sparse expert kernels against mlx-lm#2053 on one real expert layer (~0.5 GB, seconds).

A chain of 48 dependent single-token calls with 8 random experts each (cold weights), us per call.
Kept share f is set through the threshold. thr = 0 must give the output of #2053.

    cd <checkout of mlx-lm#2053> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> out.json
"""

import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.kernels import switch_glu_combine
from mlx_lm.utils import load_model

sys.path.insert(0, str(Path(__file__).parent))
from r21_sparse_kernels import down_stock, down_t, gate_up, transpose_down

SNAP = next(Path("~/.cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots").expanduser().iterdir())
CHAIN, ROUNDS, LAYER = 48, 15, 20


def main():
    mx.set_cache_limit(128 << 20)
    model, _ = load_model(SNAP, lazy=True)
    model.eval()
    glu = model.model.layers[LAYER].mlp.switch_mlp
    mx.eval(glu.parameters())
    del model
    rng = np.random.default_rng(0)
    D = 2048
    x = mx.array(rng.normal(size=(1, 1, D)).astype(np.float32)).astype(mx.bfloat16)
    inds = [mx.array(rng.choice(128, 8, replace=False).astype(np.uint32)) for _ in range(CHAIN)]
    w = mx.full((8,), 0.125, mx.float32)
    td = transpose_down(glu.down_proj)

    # threshold for a kept share f, from the gate values of all 48 calls
    a = mx.concatenate([mx.abs(mx.sigmoid(g) * g) for g in [glu.gate_proj(x[..., None, None, :], i[None, None])[0, 0, :, 0].astype(mx.float32) for i in inds]]).flatten() * 0.125
    a = mx.sort(a)
    thr = {f: a[int((1 - f) * a.size)][None] if f < 1 else mx.zeros(1) for f in (1.0, 0.7, 0.5, 0.35, 0.2)}
    mx.eval(thr, x, inds, w)

    ref = switch_glu_combine(glu, x, inds[0], w).flatten().astype(mx.float32)
    for name, y in (("A", down_stock(gate_up(glu, x, inds[0], w, thr[1.0]), inds[0], glu.down_proj, D)),
                    ("B", down_t(gate_up(glu, x, inds[0], w, thr[1.0]), inds[0], td, D))):
        print(f"thr 0, {name}: max error vs #2053 {(mx.abs(y - ref).max() / mx.abs(ref).max()).item():.1e}")
    h = gate_up(glu, x, inds[0], w, thr[0.5])
    e = mx.abs(down_t(h, inds[0], td, D) - down_stock(h, inds[0], glu.down_proj, D)).max() / mx.abs(ref).max()
    print(f"f 0.5, transposed vs stock down on the same h: {e.item():.1e}, kept {(h != 0).mean().item():.2f}")

    def chain(step):
        y = x
        for i in inds:
            y = mx.depends(x, step(y, i))
        t = time.perf_counter()
        mx.eval(y)
        return (time.perf_counter() - t) / CHAIN * 1e6

    fixed = {f: gate_up(glu, x, inds[0], w, thr[f]) for f in (1.0, 0.5, 0.2)}
    mx.eval(fixed)
    arms = {"pr2053": lambda y, i: switch_glu_combine(glu, y, i, w)}
    for f in thr:
        arms[f"A up only f={f}"] = lambda y, i, f=f: down_stock(gate_up(glu, y, i, w, thr[f]), i, glu.down_proj, D)
        arms[f"B both f={f}"] = lambda y, i, f=f: down_t(gate_up(glu, y, i, w, thr[f]), i, td, D)
    for f in fixed:
        for sg in (2, 4, 12):
            arms[f"down_t sg={sg} f={f}"] = lambda y, i, f=f, sg=sg: down_t(mx.depends(fixed[f], y), i, td, D, sg)
    arms["down stock"] = lambda y, i: down_stock(mx.depends(fixed[1.0], y), i, glu.down_proj, D)
    for spt in (1, 2, 8):
        arms[f"gate_up spt={spt} f=0.5"] = lambda y, i, spt=spt: gate_up(glu, y, i, w, thr[0.5], spt)
    us = {n: [] for n in arms}
    for r in range(ROUNDS + 1):
        for n in list(arms)[:: 1 if r % 2 else -1]:
            t = chain(arms[n])
            if r:
                us[n].append(t)
    out = {n: {"us": round(statistics.median(t), 1), "min": round(min(t), 1)} for n, t in us.items()}
    for n, r in out.items():
        print(f"{n:26s} {r['us']:6.1f}  (min {r['min']:.1f})")
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(f"peak {mx.get_peak_memory() / 1e9:.2f} GB")


main()
