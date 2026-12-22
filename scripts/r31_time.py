"""Round 31: raw bits and ms per token of Qwen3.6-35B-A3B (4-bit), stock mlx-lm against the kernels of r31_qwen36.py.

    cd <mlx-lm main checkout> && PYTHONPATH=. python <this file> <model folder> out.json
With only the first shard in the folder it builds a stand-in: layers 0 to 7 five times, the embedding as lm_head and
random tokens. Set CODED=1 for a third arm, the coded scales of r32_coded.py. Greedy; every run starts from a copy of one cache that stock code filled. Stops if swap grows by 0.5 GB.
"""

import copy
import glob
import json
import os
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen3_5 import config, model as qwen35
from mlx_lm.tokenizer_utils import load as load_tokenizer

sys.path.insert(0, str(Path(__file__).parent))
import hashlib

from r27_full_qwen4 import ROOT, SWAP0, digest, guard, swap
from r31_qwen36 import Step, stock_model, supported
from r33_overlap import Step as Overlap
from r34_late_state import Step as Late, flush

N, ROUNDS = int(os.environ.get("N", 64)), int(os.environ.get("ROUNDS", 3))
CONTEXTS = [int(c) for c in os.environ.get("CONTEXTS", "46,4000").split(",")]


def load(path, unit=8):
    """The model, or a stand-in if only the first shard is there."""
    cfg, files = json.loads((path / "config.json").read_text()), sorted(glob.glob(str(path / "model-*.safetensors")))
    full = len(files) == int(files[0][-17:-12]) and os.environ.get("STANDIN") is None
    text = cfg["text_config"] | ({} if full else {"num_hidden_layers": unit})
    text.pop("layer_types", None)
    m = qwen35.Model(config.ModelArgs.from_dict(cfg | {"text_config": text}))
    w = {}
    for f in files if full else files[:1]:
        w |= mx.load(f)
    if not full:
        w = {k: v for k, v in w.items() if ".layers." not in k or int(k.split(".layers.")[1].split(".")[0]) < unit}
        w |= {k.replace("model.embed_tokens", "lm_head"): v for k, v in w.items() if "embed_tokens" in k}
        w["language_model.model.norm.weight"] = w["language_model.model.layers.0.input_layernorm.weight"]
    w, q = m.sanitize(w), cfg["quantization"]
    own = {k.removeprefix("language_model."): v for k, v in q.items() if isinstance(v, dict)}

    def predicate(p, l):
        if not hasattr(l, "to_quantized") or f"{p}.scales" not in w:
            return False
        return next((v for k, v in own.items() if p.endswith(k.removeprefix("model."))), True)

    nn.quantize(m, group_size=q["group_size"], bits=q["bits"], class_predicate=predicate)
    m.load_weights(list(w.items()), strict=True)
    m.eval()
    w.clear()
    for i, (_, p) in enumerate(tree_flatten(m.parameters())):
        mx.eval(p)
        if i % 40 == 0:
            guard()
    lm = m.model.language_model
    if not full:
        lm.layers = lm.layers * (40 // unit)
    print(f"{'full model' if full else 'stand-in'}: {len(lm.layers)} layers, {mx.get_active_memory() / 1e9:.1f} GB, kernels support it: {supported(lm)}", flush=True)
    return m, full


def main():
    path = Path(sys.argv[1])
    m, full = load(path)
    lm = m.model.language_model
    if full:
        text = load_tokenizer(path).encode("".join((ROOT / "docs" / f).read_text() for f in ("RESULTS.md", "RESEARCH.md", "ACHIEVEMENTS.md")))
    else:
        text = mx.random.randint(0, 248000, (20000,), key=mx.random.key(1)).tolist()
    arms, stock_linear = {"stock": None, "kernels": Step(), "overlap": Overlap(), "late state": Late()}, nn.QuantizedLinear.__call__
    if os.environ.get("CODED"):
        import r32_coded

        print(f"groups that keep their stored scale: {r32_coded.add_codes(m):.3%}, {mx.get_active_memory() / 1e9:.1f} GB with the codes", flush=True)
        arms["coded"] = r32_coded.Step()

    def head(l, x):
        """lm_head for one token with coded scales; every other matmul as it was."""
        return r32_coded.qmv(l, x) if l is m.lm_head and x.shape[:2] == (1, 1) else stock_linear(l, x)

    def use(arm):
        step = arms[arm]
        qwen35.Qwen3_5TextModel.__call__ = (lambda self, *a, **k: step(self, *a, **k)) if step else stock_model
        nn.QuantizedLinear.__call__ = head if arm == "coded" else stock_linear

    def go(arm, ctx, start, n, keep=False):
        use(arm)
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

    out = {"mlx": mx.__version__, "full_model": full, "tokens": N}
    with wired_limit(m, [generation_stream]):
        for ctx in CONTEXTS:
            use("stock")
            start = make_prompt_cache(m)
            for i in range(0, ctx, 512):
                mx.eval(m.model.language_model(mx.array(text[i : min(i + 512, ctx)])[None], cache=start))
            ref = go("stock", ctx, start, N, True)
            same = {a: go(a, ctx, start, N, True) == ref for a in arms}
            ms = {a: [] for a in arms}
            for r in range(ROUNDS + 1):
                for a in list(arms)[:: 1 if r % 2 else -1]:
                    t = go(a, ctx, start, N if r else 8)
                    if r:
                        ms[a].append(t)
            out[ctx] = {"same_bits": same, "different_tokens_in_text": len(set(ref[0])), "ms": ms}
            for a, v in ms.items():
                print(f"{ctx:6d}  {a:10s}{statistics.median(v):7.2f} ms ({min(v):.2f} to {max(v):.2f})  {1e3 / statistics.median(v):5.1f} tok/s  {statistics.median(s / x for s, x in zip(ms['stock'], v)):.3f}x  same bits: {same[a]}", flush=True)
    used = min(len(s.params) for s in arms.values() if s)
    assert used == len({id(l) for l in lm.layers}), used
    out |= {"peak_gb": mx.get_peak_memory() / 1e9, "swap_mb": [SWAP0, swap()]}
    print(f"peak {out['peak_gb']:.1f} GB, swap {SWAP0:.0f} -> {swap():.0f} MB, layers on the fast path {used}")
    json.dump(out, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
