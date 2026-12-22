"""Round 36: what each piece gives alone on Qwen3.6, as a pull request would have it: one block's __call__ replaced for
one token, nothing else changed, no trace of the whole layer. The kernels of mlx-lm #2053 and #2054 are measured in the same place.

    ram.py 5 r36_parts.py <Qwen3.6 folder> <out.json>       env STANDIN=1, SWITCH=<switch_glu.py of #2053>, ROUTER=<softmax_topk.py of #2054>, CTX, ROUNDS, N"""

import copy
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache

sys.path.insert(0, str(Path(__file__).parent))
import r31_qwen36 as k
import r33_overlap
import r37_one_kernel
import r31_time
from r27_full_qwen4 import digest, guard
from r34_late_state import Step as Late, flush

CTX, ROUNDS, N = int(os.environ.get("CTX", 46)), int(os.environ.get("ROUNDS", 4)), int(os.environ.get("N", 64))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def theirs(router):
    """The block with the experts of #2053, and with the router of #2054 if asked for."""
    combine = module("mlx_lm.kernels.switch_glu", os.environ["SWITCH"])._combine_fn(0, 64, 4)
    topk = module("softmax_topk", os.environ["ROUTER"]).softmax_topk

    def moe(b, x):
        if router:
            inds, w = topk(b.gate(x), top_k=b.top_k, normalize=True)
        else:
            p = mx.softmax(b.gate(x), axis=-1, precise=True)
            inds = mx.argpartition(p, kth=-b.top_k, axis=-1)[..., -b.top_k :]
            w = mx.take_along_axis(p, inds, axis=-1)
            w = w / w.sum(axis=-1, keepdims=True)
        g = b.switch_mlp
        y = combine(x, inds, w, *(a for l in (g.gate_proj, g.up_proj, g.down_proj) for a in (l.weight, l.scales, l.biases)))
        return y.reshape(x.shape) + mx.sigmoid(b.shared_expert_gate(x)) * b.shared_expert(x)

    return moe


class _State(list):
    lengths = None

    def advance(self, n):
        pass


def _linear(l, h, r, conv, state):
    c = _State([conv, state])
    h = h + r
    h = h + l.linear_attn(l.input_layernorm(h), None, c)
    return h, l.mlp(l.post_attention_layernorm(h)), c[0], c[1]


def _pre(l, h, r, offset):
    h = h + r
    a, x = l.self_attn, l.input_layernorm(h)
    q, gate = mx.split(a.q_proj(x).reshape(1, 1, a.num_attention_heads, -1), 2, axis=-1)
    q = a.rope(a.q_norm(q).transpose(0, 2, 1, 3), offset=offset)
    key = a.rope(a.k_norm(a.k_proj(x).reshape(1, 1, a.num_key_value_heads, -1)).transpose(0, 2, 1, 3), offset=offset)
    return h, q, key, a.v_proj(x).reshape(1, 1, a.num_key_value_heads, -1).transpose(0, 2, 1, 3), gate


def _post(l, h, out, gate):
    h = h + l.self_attn.o_proj(out.transpose(0, 2, 1, 3).reshape(1, 1, -1) * mx.sigmoid(gate.reshape(1, 1, -1)))
    return h, l.mlp(l.post_attention_layernorm(h))


class Traced(k.Step):
    """The layers of mlx-lm, traced once per kind by mx.compile; no kernel of ours."""

    parts = (_linear, _pre, _post)


def main():
    m, full = r31_time.load(Path(sys.argv[1]))
    lm = m.model.language_model
    linear, block = next(type(l.linear_attn) for l in lm.layers if l.is_linear), type(lm.layers[0].mlp)
    stock_net, stock_moe = linear.__call__, block.__call__
    calls = {"net": 0, "moe": 0}

    def attention(delta):
        return lambda self, x, mask=None, cache=None: net(self, x, mask, cache, delta)

    def net(self, x, mask=None, cache=None, delta=k.delta):
        if x.shape[:2] != (1, 1) or mask is not None or cache is None or cache[1] is None:
            return stock_net(self, x, mask, cache)
        calls["net"] += 1
        y, cache[0], cache[1] = delta(self, x, cache[0], cache[1])
        cache.advance(1)
        return y

    def one(moe):
        def call(self, x):
            if x.shape[:2] != (1, 1):
                return stock_moe(self, x)
            calls["moe"] += 1
            return moe(self, x)
        return call

    ours, late, traced, traced_ours = one(r33_overlap.moe), Late(), Traced(), Traced()
    arms = {"stock": {}, "attention block": {"net": net}, "attention one kernel": {"net": attention(r37_one_kernel.delta)}, "MoE block": {"moe": ours}, "one kernel + MoE block": {"net": attention(r37_one_kernel.delta), "moe": ours}, "both blocks": {"net": net, "moe": ours},
            "traced layers only": {"step": traced}, "traced + both blocks": {"step": traced_ours, "net": net, "moe": ours},
            "#2053": {"moe": one(theirs(False))}, "#2053 + #2054": {"moe": one(theirs(True))}, "whole step (round 34)": {"step": late}}
    if "ARMS" in os.environ:
        arms = {a: arms[a] for a in os.environ["ARMS"].split(",")}
    text = mx.random.randint(0, 248000, (CTX + 1,), key=mx.random.key(1)).tolist()

    def use(a):
        p = arms[a]
        linear.__call__, block.__call__ = p.get("net", stock_net), p.get("moe", stock_moe)
        type(lm).__call__ = (lambda self, *x, **y: p["step"](self, *x, **y)) if "step" in p else k.stock_model

    windows = {}

    def go(a, start, n, keep=False):
        use(a)
        cache, h, toks, at = copy.deepcopy(start), hashlib.sha256(), [], []
        for i, (t, lp) in enumerate(generate_step(mx.array(text[CTX:]), m, max_tokens=n, prompt_cache=cache)):
            if i == 0:
                t0 = time.perf_counter()
            toks.append(t)
            at.append(time.perf_counter())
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
        if n > 256:  # a long answer: ms per token in each stretch of 128 tokens
            windows.setdefault(a, []).append([(at[i + 127] - at[i]) / 127 * 1e3 for i in range(0, n - 127, 128)])
        return ms

    with wired_limit(m, [generation_stream]):
        use("stock")
        start = make_prompt_cache(m)
        for i in range(0, CTX, 512):
            mx.eval(lm(mx.array(text[i : min(i + 512, CTX)])[None], cache=start))
        ref, same = go("stock", start, N, True), {}
        for a in arms:
            calls.update(net=0, moe=0)
            same[a] = go(a, start, N, True) == ref
            assert all(calls[p] > 0 for p in arms[a] if p in calls), a
        ms = {a: [] for a in arms}
        for r in range(ROUNDS + 1):
            for a in list(arms)[:: 1 if r % 2 else -1]:
                t = go(a, start, N if r else 8)
                if r:
                    ms[a].append(t)
    for a, v in ms.items():
        print(f"{CTX:5d}  {a:24s}{statistics.median(v):7.2f} ms ({min(v):.2f} to {max(v):.2f})  {statistics.median(s / x for s, x in zip(ms['stock'], v)):.3f}x  same bits: {same[a]}", flush=True)
    json.dump({"full_model": full, "context": CTX, "same_bits": same, "ms": ms, "windows": windows, "peak_gb": mx.get_peak_memory() / 1e9}, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
