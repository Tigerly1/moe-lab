"""Round 29: raw bits and ms per token with the fused long-context attention, on the full Qwen4 or on the stand-in.

    cd <mlx-lm main checkout> && PYTHONPATH=. python <this file> <model folder> out.json
    or, for the stand-in, with the arguments of r25_qwen4.py and out.json last
"""

import copy
import json
import os
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen4_exp import model as qwen4

sys.path.insert(0, str(Path(__file__).parent))
import r26_moe
from r26_model import Step, stock_model
from r27_full_qwen4 import ROOT, digest, guard, hashlib, load, load_tokenizer
from r29_attention import attention_token
from r29_ngram import ngram_token
from r33_qwen4 import block as overlap
from r34_qwen4 import Step as Late, flush

N, ROUNDS = int(os.environ.get("N", 64)), int(os.environ.get("ROUNDS", 3))
CONTEXTS = [int(c) for c in os.environ.get("CONTEXTS", "46,2300,4033,8000").split(",")]


def trimmed(path, rows=10007):
    """The real model, but only the first rows of the 12 GB of n-gram tables: 20 GB in place of 32. The lookup does the
    same work on other rows, so the text differs from the real model; the arms still get the same input."""
    from r35_layers import lazy_model

    m = lazy_model(path)
    for l in m.layers:
        if l.ple is not None:
            e = l.ple.ple_embedding
            for h, t in enumerate(e.ngram_embedding):
                w, sc, b = (mx.array(np.array(p[:rows])) for p in t.parts)
                small = nn.QuantizedEmbedding(rows, 128, group_size=64, bits=4)
                small.weight, small.scales, small.biases = w, sc.view(mx.bfloat16), b.view(mx.bfloat16)
                e.ngram_embedding[h] = small
            e.head_vocab_sizes = [rows] * len(e.head_vocab_sizes)
            e._sizes = mx.full(e._sizes.shape, rows, mx.int64)
    for i, (_, p) in enumerate(tree_flatten(m.parameters())):
        mx.eval(p)
        if i % 40 == 0:
            guard()
    return m


def main():
    path = Path(sys.argv[-2])
    if path.is_dir():
        m = trimmed(path) if os.environ.get("TRIM") == "1" else load(path)
        text = load_tokenizer(path).encode("".join((ROOT / "docs" / f).read_text() for f in ("RESULTS.md", "RESEARCH.md", "ACHIEVEMENTS.md")))
    else:
        from r26_full_check import stand_in  # reads sys.argv as r25_qwen4.py does

        m = stand_in(sys.argv[3])
        text = mx.random.randint(0, 248000, (20000,), key=mx.random.key(1)).tolist()
    layers = list({id(l): l for l in m.layers}.values())
    gates = [(l.mlp.gate.weight, l.mlp.gate.weight.astype(mx.float32)) for l in layers]
    mx.eval(gates)
    arms = {"stock": None, "round 26": Step(r26_moe.block, True), "+ attention": Step(r26_moe.block, True, attention=attention_token),
            "+ n-gram": Step(r26_moe.block, True, attention_token, ngram_token),
            "+ overlap": Step(overlap, True, attention_token, ngram_token), "+ late state": Late(overlap, attention_token, ngram_token)}

    if "ARMS" in os.environ:
        arms = {a: arms[a] for a in os.environ["ARMS"].split(",")}

    def go(arm, ctx, start, n, keep=False):
        step = arms[arm]
        qwen4.Qwen4ExpModel.__call__ = (lambda self, *a, **k: step(self, *a, **k)) if step else stock_model
        for l, g in zip(layers, gates):
            l.mlp.gate.weight = g[step is not None and arm not in ("+ overlap", "+ late state")]  # the overlap reads bf16
        cache, h, toks = copy.deepcopy(start), hashlib.sha256(), []
        for i, (t, lp) in enumerate(generate_step(mx.array(text[ctx : ctx + 1]), m, max_tokens=n, prompt_cache=cache)):
            if i == 0:
                t0 = time.perf_counter()
            toks.append(t)
            if keep:
                digest(h, lp)
        ms = (time.perf_counter() - t0) / (n - 1) * 1e3
        guard()
        if keep:
            flush(cache)
            for _, a in tree_flatten([c.state for c in cache]):
                if isinstance(a, mx.array):
                    digest(h, a)
            return toks, h.hexdigest()
        return ms

    out = {"tokens": N}
    with wired_limit(m, [generation_stream]):
        for ctx in CONTEXTS:
            qwen4.Qwen4ExpModel.__call__ = stock_model
            start = make_prompt_cache(m)
            for i in range(0, ctx, 512):
                mx.eval(m.model(mx.array(text[i : min(i + 512, ctx)])[None], cache=start))
            ref = go("stock", ctx, start, N, True)
            same = {a: go(a, ctx, start, N, True) == ref for a in list(arms)[1:]}
            ms = {a: [] for a in arms}
            for r in range(ROUNDS + 1):
                for a in list(arms)[:: 1 if r % 2 else -1]:
                    t = go(a, ctx, start, N if r else 8)
                    if r:
                        ms[a].append(t)
            out[ctx] = {"same_bits": same, "ms": ms}
            for a, v in ms.items():
                print(f"{ctx:6d}  {a:12s}{statistics.median(v):7.2f} ms ({min(v):.2f} to {max(v):.2f})  {statistics.median(s / x for s, x in zip(ms['stock'], v)):.3f}x  same bits: {same.get(a, '-')}", flush=True)
    print(f"peak {mx.get_peak_memory() / 1e9:.1f} GB")
    out["peak_gb"] = mx.get_peak_memory() / 1e9
    json.dump(out, open(sys.argv[-1], "w"), indent=1)


if __name__ == "__main__":
    main()
