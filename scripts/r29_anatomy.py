"""Round 29: where the time of the fused step goes on Qwen4: the full model, or the stand-in if the path is one file. Each arm leaves out one part; the text is then
nonsense, only the time counts. Left out means: the part is not run at all, its input goes on.

    cd <mlx-lm main checkout> && PYTHONPATH=. python <this file> <model folder> out.json
    or, for the stand-in, with the arguments of r25_qwen4.py and out.json last
"""

import copy
import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen4_exp import model as qwen4

sys.path.insert(0, str(Path(__file__).parent))
import r26_hyper as fused
import r26_model as rm
import r26_moe
from r27_full_qwen4 import ROOT, guard, load, load_tokenizer

N, ROUNDS = 64, 3


def linear_without(layer, h, x, inj, conv, state):
    h, x, inj = fused.residual(layer.attn_hyper_connection, h, x, inj)
    return *rm._mlp(layer, h, x, inj), conv, state


class Without(rm.Step):
    def __init__(self, part=None):
        super().__init__((lambda moe, x: x) if part == "moe" else r26_moe.block, True)
        self.part = part
        if part == "linear attention":
            self.linear = linear_without

    def __call__(self, model, ids, cache=None, input_embeddings=None):
        if not self.fits(model, ids, cache):
            return rm.stock_model(model, ids, cache, input_embeddings)
        saved, full = {}, [l for l in model.layers if l.layer_type != "linear_attention"]
        if self.part == "n-gram layer":
            for l in model.layers:
                if l.ple is not None:
                    saved[id(l)], l.ple = l.ple, None
        cls = type(full[0].self_attn)
        old = cls.__call__
        if self.part == "full attention":
            cls.__call__ = lambda self, x, mask=None, cache=None: x
        mixer = type(model.hyper_connection_mixer)
        old_mixer = mixer.__call__
        if self.part == "mixer":
            mixer.__call__ = lambda self, h: h[..., : self.d]
        try:
            return super().__call__(model, ids, cache)
        finally:
            cls.__call__, mixer.__call__ = old, old_mixer
            for l in model.layers:
                if id(l) in saved:
                    l.ple = saved[id(l)]


def main():
    path = Path(sys.argv[-2])
    if path.is_dir():
        m = load(path)
        text = load_tokenizer(path).encode((ROOT / "docs/RESULTS.md").read_text() + (ROOT / "docs/RESEARCH.md").read_text())
    else:
        from r26_full_check import stand_in  # reads sys.argv as r25_qwen4.py does

        m = stand_in(sys.argv[3])
        text = mx.random.randint(0, 248000, (5000,), key=mx.random.key(1)).tolist()
    for l in {id(l): l for l in m.layers}.values():
        l.mlp.gate.weight = l.mlp.gate.weight.astype(mx.float32)
        mx.eval(l.mlp.gate.weight)
    parts = ["nothing", "n-gram layer", "full attention", "linear attention", "moe", "mixer", "lm_head"]
    steps = {p: Without(None if p == "nothing" else p) for p in parts}
    head = type(m).__call__
    out = {}
    with wired_limit(m, [generation_stream]):
        for ctx in (46, 4033):
            start = make_prompt_cache(m)
            for i in range(0, ctx, 512):
                mx.eval(m.model(mx.array(text[i : min(i + 512, ctx)])[None], cache=start))
            ms, cpu = {p: [] for p in parts}, {p: [] for p in parts}
            for r in range(ROUNDS + 1):
                for p in parts[:: 1 if r % 2 else -1]:
                    qwen4.Qwen4ExpModel.__call__ = lambda self, *a, _s=steps[p], **k: _s(self, *a, **k)
                    if p == "lm_head":
                        type(m).__call__ = lambda self, ids, cache=None, **k: self.model(ids, cache)
                    cache = copy.deepcopy(start)
                    for i, _ in enumerate(generate_step(mx.array(text[ctx : ctx + 1]), m, max_tokens=N if r else 8, prompt_cache=cache)):
                        if i == 0:
                            t0, c0 = time.perf_counter(), time.thread_time()
                    if r:
                        ms[p].append((time.perf_counter() - t0) / (N - 1) * 1e3)
                        cpu[p].append((time.thread_time() - c0) / (N - 1) * 1e3)
                    type(m).__call__, qwen4.Qwen4ExpModel.__call__ = head, rm.stock_model
                    guard()
            out[ctx] = {"ms": ms, "cpu_ms": cpu}
            full = statistics.median(ms["nothing"])
            for p in parts:
                t = statistics.median(ms[p])
                print(f"context {ctx:5d}  without {p:17s}{t:7.2f} ms  saves {full - t:5.2f}  main thread {statistics.median(cpu[p]):5.2f} ms", flush=True)
    json.dump(out, open(sys.argv[-1], "w"), indent=1)


if __name__ == "__main__":
    main()
