"""Round 25: does the single-chat stack carry over to Qwen4-35B-A3B? Speed only, on a ~2.6 GB stand-in.

Four real layers of mlx-community/Qwen4-35B-A3B-4bit-text (8 to 11: three linear-attention, one full) repeated 10
times, so 40 layers as in the model. Embedding, output mixer and lm_head are random with the right shapes and bits:
the text is noise and quality cannot be judged. Missing: the n-gram layer (one of 40). Greedy generate_step, one chat.
  stock        mlx-lm main
  exact        fused expert kernels (#2053) + fused router (#2054)          +limit: no MB limit per command buffer
  skip         neuron skipping (60% of up, 40% of down read) + router
  compiled     each decoder layer is one mx.compile function (r25_compiled.py)
  hyper        compiled layers + the fused hyper-connection kernels (r26_hyper.py)
  fused        hyper + the bit-exact MoE block (r26_moe.py)
  all          fused + the two-kernel linear attention (r26_delta.py)
  gate32       router weights cast to float32 once, not in every step
  eager K      the GPU gets the work every K layers while the host still builds the rest (the idea of mlx-lm#2167)
  no ...       that part removed: a rough share of the step, not a proposal (removing work also changes overlap)

    cd <mlx-lm main checkout> && PYTHONPATH=. python <this file> <switch_glu.py of #2053> <softmax_topk.py of #2054> <model part> out.json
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
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen4_exp import config, layers, model as qwen4


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    sys.modules[name] = m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


fused, router = module("mlx_lm.kernels.switch_glu", sys.argv[1]), module("softmax_topk", sys.argv[2])
sys.path.insert(0, str(Path(__file__).parent))
from r25_compiled import compiled_layer, stock_layer
from r26_model import Step, stock_model
import r26_moe
from r21_sparse_kernels import down_t, gate_up, transpose_down

FIRST, LAYERS, REPEAT, N, ROUNDS, UP, DOWN, Q = 8, 4, 10, 96, int(os.environ.get("ROUNDS", 5)), 0.6, 0.4, dict(group_size=64, bits=4)
CTX = int(os.environ.get("CTX", 64))  # tokens of context before the first timed step
ONLY = os.environ.get("ARMS", "").split(",") if os.environ.get("ARMS") else None
HOST = {"build": 0.0, "submit": 0.0, "cpu": 0.0}  # seconds of the main thread in the model call and in mx.async_eval, and CPU seconds of both
Block, Residual = layers.SparseMoeBlock, layers.GatedResidual
stock_block, stock_residual, T, THR, KEPT, SEEN = Block.__call__, Residual.__call__, {}, {}, [], {}
D = 2048


def timed(fn, which):
    def call(*a, **k):
        t, c = time.perf_counter(), time.thread_time()
        out = fn(*a, **k)
        HOST[which] += time.perf_counter() - t
        HOST["cpu"] += time.thread_time() - c
        return out

    return call


def layer_call(fast, eager):
    """The decoder layer: compiled or not, and with `eager` the GPU gets the work every `eager` layers."""
    base, seen = compiled_layer if fast else stock_layer, [0]

    def call(self, h, **k):
        h = base(self, h, **k)
        seen[0] += 1
        if eager and h.shape[1] == 1 and seen[0] % eager == 0:
            mx.async_eval(h)
        return h

    return call if eager else base


def build(part):
    cfg = json.loads((Path(part).parent / "config.json").read_text())["text_config"]
    cfg |= {"num_hidden_layers": LAYERS, "layer_types": cfg["layer_types"][FIRST : FIRST + LAYERS], "ple_layer_ids": []}
    m = qwen4.Model(config.ModelArgs.from_dict({"model_type": "qwen4_exp", "text_config": cfg}))
    w = {}
    for k, v in mx.load(part).items():
        head, _, rest = k.partition(".layers.")
        i, _, name = rest.partition(".")
        if rest and FIRST <= int(i) < FIRST + LAYERS:
            w[f"model.layers.{int(i) - FIRST}.{name}"] = v
    nn.quantize(m, **Q, class_predicate=lambda p, l: hasattr(l, "to_quantized") and (f"{p}.scales" in w or ".layers." not in p))
    names = {k for k, _ in nn.utils.tree_flatten(m.parameters()) if ".layers." in k}
    assert names == set(w), sorted(names ^ set(w))[:10]
    m.load_weights(list(w.items()), strict=False)
    m.set_dtype(mx.bfloat16, lambda t: False)
    for l, scale in ((m.model.embed_tokens, 1.0), (m.lm_head, 0.02)):
        rows = [mx.quantize((scale * mx.random.normal((8192, D))).astype(mx.bfloat16), **Q) for _ in range(-(-l.scales.shape[0] // 8192))]
        l.weight, l.scales, l.biases = [mx.concatenate(p)[: l.scales.shape[0]] for p in zip(*rows)]
        mx.eval(l.parameters())
    mix = m.model.hyper_connection_mixer
    for l in (mix.input_mix_weight_down, mix.input_mix_weight_up):
        l.scales, l.biases = l.scales.astype(mx.bfloat16), l.biases.astype(mx.bfloat16)
    mix.hc_norm.weight = mix.hc_norm.weight.astype(mx.bfloat16)
    m.model.layers = m.model.layers * REPEAT
    m.eval()
    mx.eval(m.parameters())
    return m


@mx.compile
def _skip(x, inds, w, thr, thr2, gw, gs, gb, uw, us, ub, tw, ts, tb):
    from types import SimpleNamespace as NS

    h = gate_up(NS(gate_proj=NS(weight=gw, scales=gs, biases=gb), up_proj=NS(weight=uw, scales=us, biases=ub)), x, inds, w, thr)
    return down_t(h, inds, (tw, ts, tb), D, sg=8, thr=thr2).reshape(x.shape)


def experts(glu, kind, x, inds, w):
    g, u, d = glu.gate_proj, glu.up_proj, glu.down_proj
    ws = [g.weight, g.scales, g.biases, u.weight, u.scales, u.biases]
    if kind == "exact":
        return fused._combine_fn(0, 64, 4)(x, inds, w, *ws, d.weight, d.scales, d.biases)
    if kind == "record":
        a = w[..., None] * mx.abs(nn.silu(g(x[..., None, None, :], inds)[..., 0, :])).astype(mx.float32)
        SEEN.setdefault(id(glu), []).append((a.flatten(), mx.abs(gate_up(glu, x, inds, w, mx.zeros(1)).astype(mx.float32)).flatten(), inds.flatten()))
        return (glu(x, inds) * w[..., None]).sum(-2)
    thr, thr2 = THR[id(glu)]
    if kind == "count":
        h = gate_up(glu, x, inds, w, thr)
        KEPT.append(mx.stack([(h != 0).mean(), (mx.abs(h.astype(mx.float32)) > thr2).mean()]))
    return _skip(x, inds, w, thr, thr2, *ws, *T[id(glu)])


def block(kind):
    def call(self, x):
        if x.size != x.shape[-1]:
            return stock_block(self, x)
        shared = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        if kind == "no moe":
            return shared
        inds, w = router.softmax_topk(self.gate(x.astype(mx.float32)), top_k=self.top_k, normalize=True)
        if kind == "no experts":
            return shared + w.sum(-1, keepdims=True).astype(x.dtype)
        return experts(self.switch_mlp, kind, x, inds, w).astype(x.dtype) + shared

    return call


def no_residual(self, h):
    x = h[..., :D]
    return (x, mx.ones((*h.shape[:-1], self.hc), h.dtype)) if self.use_combine else x


def no_linear(self, x, *a):
    return x


class First64(nn.Module):
    def __call__(self, x):
        return x[..., :64]


def main():
    if os.environ.get("CACHE_MB"):  # launches before qwen4_4 of round 26 used 256
        mx.set_cache_limit(int(os.environ["CACHE_MB"]) << 20)
    m = build(sys.argv[3])
    glus, head = [l.mlp.switch_mlp for l in m.layers[:LAYERS]], m.lm_head
    ids = mx.random.randint(0, 248000, (CTX,))
    attn = {c: c.__call__ for c in (layers.GatedDeltaNet, layers.Attention)}

    gates = [(l.mlp.gate.weight, l.mlp.gate.weight.astype(mx.float32)) for l in m.layers[:LAYERS]]
    mx.eval(gates)

    def run(moe=stock_block, limit=False, no=None, n=N, fast=False, eager=0, step=None, gate32=False):
        for l, g in zip(m.layers[:LAYERS], gates):
            l.mlp.gate.weight = g[gate32]
        qwen4.Qwen4ExpModel.__call__ = (lambda self, *a, **k: step(self, *a, **k)) if step else stock_model
        Block.__call__, k = moe, 0
        layers.DecoderLayer.__call__ = layer_call(fast, eager)
        Residual.__call__ = no_residual if no == "hc" else stock_residual
        layers.GatedDeltaNet.__call__ = no_linear if no == "linear" else attn[layers.GatedDeltaNet]
        layers.Attention.__call__ = (lambda self, x, *a: x) if no == "full" else attn[layers.Attention]
        m.lm_head = First64() if no == "head" else head
        with mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER=100000) if limit else contextlib.nullcontext():
            for _ in generate_step(ids, m, max_tokens=n):
                if k == 0:
                    t0 = time.perf_counter()
                    HOST.update(build=0.0, submit=0.0, cpu=0.0)
                k += 1
            return [v / (k - 1) * 1e3 for v in (time.perf_counter() - t0, HOST["build"], HOST["submit"], HOST["cpu"])]

    qwen4.Model.__call__, mx.async_eval = timed(qwen4.Model.__call__, "build"), timed(mx.async_eval, "submit")
    x = mx.random.normal((1, 1, D)).astype(mx.bfloat16)
    mlp = m.layers[0].mlp
    a, b = [f(mlp, x).astype(mx.float32) for f in (stock_block, block("exact"))]
    print(f"MoE block, fused against stock: relative error {(mx.linalg.norm(a - b) / mx.linalg.norm(a)).item():.1e}")
    n0 = CTX if CTX > 64 else 24
    toks, ref = mx.random.randint(0, 248000, (1, n0 + 16)), None
    for name, moe, fast, eager, limit in (
        ("stock", stock_block, False, 0, False), ("compiled", stock_block, True, 0, False), ("eager", stock_block, False, 4, False),
        ("limit", stock_block, False, 0, True), ("compiled +eager +limit", stock_block, True, 4, True), ("exact +compiled +eager +limit", block("exact"), True, 4, True), ("hyper", stock_block, False, 0, False), ("fused", stock_block, False, 0, False), ("all", stock_block, False, 0, False), ("all +gate32", stock_block, False, 0, False),
    ):
        if CTX > 64 and name not in ("stock", "all +gate32"):
            continue
        step = {"hyper": Step(), "fused": Step(r26_moe.block), "all": Step(r26_moe.block, True), "all +gate32": Step(r26_moe.block, True)}.get(name)
        for l, g in zip(m.layers[:LAYERS], gates):
            l.mlp.gate.weight = g["gate32" in name]
        qwen4.Qwen4ExpModel.__call__ = (lambda self, *a, **k: step(self, *a, **k)) if step else stock_model
        Block.__call__, layers.DecoderLayer.__call__ = moe, layer_call(fast, eager)
        cache = make_prompt_cache(m)
        with mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER=100000) if limit else contextlib.nullcontext():
            for i in range(0, n0, 512):
                mx.eval(m.model(toks[:, i : min(i + 512, n0)], cache=cache))
            out = mx.concatenate([m(toks[:, i : i + 1], cache=cache)[0] for i in range(n0, n0 + 16)]).astype(mx.float32)
            mx.eval(out)
        del cache
        ref = out if ref is None else ref
        print(f"logits of 16 single-token steps, {name} against stock: bit-identical {mx.array_equal(out, ref).item()}, relative error {(mx.linalg.norm(out - ref) / mx.linalg.norm(ref)).item():.1e}, same argmax {(out.argmax(-1) == ref.argmax(-1)).sum().item()}/16")
    run(block("record"), n=24)
    for g in glus:
        a, h, inds = [mx.stack(c) for c in zip(*SEEN[id(g)])]
        tn = mx.sort(a.flatten())[int((1 - UP) * a.size)]
        THR[id(g)] = tn[None], mx.sort(mx.where(a >= tn, h, 0).flatten())[int((1 - DOWN) * a.size)][None]
        T[id(g)] = transpose_down(g.down_proj)
        mx.eval(THR[id(g)])
        print("experts used in 23 steps x 10 uses:", len(set(inds.flatten().tolist())), "of 256", end="; ")
    SEEN.clear()
    run(block("count"), n=24)
    kept = [round(v, 3) for v in mx.stack(KEPT).mean(0).tolist()]
    print("read from up / down:", kept)
    HC, HCEX, FU, AL, ALG = Step(), Step(block("exact")), Step(r26_moe.block), Step(r26_moe.block, True), Step(r26_moe.block, True)
    EX, SK, NE, NM = [block(k) for k in ("exact", "skip", "no experts", "no moe")]
    arms = {
        "stock": {}, "exact": dict(moe=block("exact")), "exact +limit": dict(moe=block("exact"), limit=True),
        "compiled": dict(fast=True), "compiled +limit": dict(fast=True, limit=True),
        "limit": dict(limit=True), "eager 4": dict(eager=4), "eager 8": dict(eager=8), "compiled +eager 4": dict(fast=True, eager=4), "compiled +eager 8": dict(fast=True, eager=8),
        "compiled +eager 4 +limit": dict(fast=True, eager=4, limit=True), "exact +compiled +eager 4 +limit": dict(moe=EX, fast=True, eager=4, limit=True),
        "gate32": dict(gate32=True), "all": dict(step=AL), "all +gate32": dict(step=ALG, gate32=True), "all +gate32 +limit": dict(step=ALG, gate32=True, limit=True), "fused": dict(step=FU), "fused +limit": dict(step=FU, limit=True), "hyper": dict(step=HC), "hyper +limit": dict(step=HC, limit=True), "hyper +exact": dict(step=HCEX), "hyper +exact +limit": dict(step=HCEX, limit=True),
        "C no hc": dict(fast=True, no="hc"), "C no linear": dict(fast=True, no="linear"), "C no full": dict(fast=True, no="full"),
        "C no experts": dict(fast=True, moe=NE), "C no moe": dict(fast=True, moe=NM), "C no head": dict(fast=True, no="head"), "C exact": dict(fast=True, moe=EX),
        "exact +compiled": dict(moe=EX, fast=True), "exact +limit +compiled": dict(moe=EX, limit=True, fast=True),
        "skip +limit +compiled": dict(moe=SK, limit=True, fast=True),
        "skip": dict(moe=block("skip")), "skip +limit": dict(moe=block("skip"), limit=True),
    } | {f"exact +limit, {n}": dict(moe=block(k), limit=True, no=o) for n, k, o in (
        ("no experts", "no experts", None), ("no router, no experts", "no moe", None), ("no linear attention", "exact", "linear"),
        ("no full attention", "exact", "full"), ("no hyper-connections", "exact", "hc"), ("no lm_head", "exact", "head"))}
    arms = {a: v for a, v in arms.items() if not ONLY or a in ONLY}
    ms, host = {a: [] for a in arms}, {a: [] for a in arms}
    with wired_limit(m, [generation_stream]):
        for r in range(ROUNDS + 1):
            for a in list(arms)[:: 1 if r % 2 else -1]:
                t = run(**arms[a])
                if r:
                    ms[a].append(t[0])
                    host[a].append(t[1:])
    med = {a: statistics.median(v) for a, v in ms.items()}
    for a, v in ms.items():
        print(f"{a:38s}{med[a]:7.2f} ms  ({min(v):.2f} to {max(v):.2f})  {med['stock'] / med[a]:.2f}x   host: build {statistics.median(h[0] for h in host[a]):.2f} submit {statistics.median(h[1] for h in host[a]):.2f} CPU {statistics.median(h[2] for h in host[a]):.2f}" + (f"   part: {med['exact +limit'] - med[a]:.2f} ms" if ", no" in a else ""))
    json.dump({"mlx": mx.__version__, "read_up_down": kept, "host_build_submit": host, "ms": {a: [round(x, 3) for x in v] for a, v in ms.items()}}, open(sys.argv[4], "w"), indent=1)
    print(f"peak {mx.get_peak_memory() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
