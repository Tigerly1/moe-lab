"""Round 23: cost of the expert layer when T tokens of ONE chat go in one step (verifying guessed tokens).

Random 4-bit experts, two shapes: Qwen3-30B-A3B (F = 768) and Qwen4-35B-A3B (F = 512). U unique experts per step,
every one shared by exactly m of the T * 8 slots. Chain of 24 dependent calls, us per call:
  stock   SwitchGLU of mlx-lm main      pr2044   switch_glu_by_expert      floor   U experts' bytes at 228 GB/s

    cd <checkout of mlx-lm#2044> && PYTHONPATH=. python <this file> out.json
"""

import json
import statistics
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx_lm.layers.moe as moe
import numpy as np
from mlx_lm.kernels.switch_glu_batch import switch_glu_by_expert
from mlx_lm.layers.moe import SwitchGLU

D, E, CHAIN = 2048, 96, 24


def link(x, y):
    """x, but the GPU has to finish y first. mx.depends alone puts no barrier between the kernels of two calls."""
    return x + 0 * y.reshape(-1)[: x.size].reshape(x.shape).astype(x.dtype)


def main():
    mx.set_cache_limit(256 << 20)
    rng, out = np.random.default_rng(0), []
    for name, F in (("qwen3", 768), ("qwen4", 512)):
        glu = SwitchGLU(D, F, E)
        nn.quantize(glu, group_size=64, bits=4)
        glu.set_dtype(mx.bfloat16)
        glu.eval()
        mx.eval(glu.parameters())
        cases = {}
        for T in (1, 2, 4, 8):
            for m in (1, 2, 4, 8):
                if m > T or (T * 8) // m > E:
                    continue
                U, inds = T * 8 // m, []
                for _ in range(CHAIN):
                    ex = rng.choice(E, U, replace=False)
                    # each expert on m different tokens: groups of m tokens share 8 experts
                    inds.append(mx.array(np.concatenate([np.repeat(ex[g * 8 : g * 8 + 8][None], m, 0) for g in range(T // m)]).astype(np.uint32))[None])
                x = mx.random.normal((1, T, D)).astype(mx.bfloat16)
                mx.eval(x, inds)
                cases[T, m] = (x, inds)

        def stock(x, i):
            moe.switch_glu_by_expert = lambda *_: None
            y = SwitchGLU.__call__(glu, x, i)
            moe.switch_glu_by_expert = switch_glu_by_expert
            return y

        calls = {"stock": stock, "pr2044": glu}
        us = {(c, a): [] for c in cases for a in calls}
        for r in range(8):
            for c, a in list(us)[:: 1 if r % 2 else -1]:
                x, inds = cases[c]
                y = x
                for i in inds:
                    y = link(x, calls[a](y, i))
                t = time.perf_counter()
                mx.eval(y)
                if r:
                    us[c, a].append((time.perf_counter() - t) / CHAIN * 1e6)
        mb = 3 * D * F * 0.5625 / 1e6
        for T, m in cases:
            U = T * 8 // m
            row = {"shape": name, "T": T, "shared_by": m, "unique": U, **{a: round(statistics.median(us[(T, m), a]), 1) for a in calls}, "floor": round(U * mb / 0.228, 1)}
            row["pr_over_floor"] = round(row["pr2044"] / row["floor"], 2)
            out.append(row)
            print({k: v for k, v in row.items()})
    json.dump(out, open(sys.argv[1], "w"), indent=1)


main()
