"""Round 27: the whole Qwen4-35B-A3B (4-bit), real text, one chat: stock mlx-lm against the bit-exact kernels of round 26.

One copy of the weights serves all arms (about 32 GB). Greedy. The prompt is read once per context by stock code, and
every run starts from a copy of that cache. Two parts:
  bits   hash of every token, of the raw bits of every log-probability, and of every cache array at the end
  time   ms per token in interleaved rounds; the first token is not counted
Stops if swap grows by more than 0.5 GB.

    cd <mlx-lm main checkout> && PYTHONPATH=. python <this file> <model folder> out.json bits|time
"""

import copy
import glob
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen4_exp import config, model as qwen4
from mlx_lm.tokenizer_utils import load as load_tokenizer

sys.path.insert(0, str(Path(__file__).parent))
import r26_moe
from r26_model import Step, stock_model, supported

ROOT = Path(__file__).parent.parent
N, ROUNDS = int(os.environ.get("N", 128)), int(os.environ.get("ROUNDS", 4))
QUESTIONS = {
    "english": "Explain in detail how a mixture-of-experts language model chooses its experts, and why this helps on a laptop.",
    "polish": "Wyjaśnij krok po kroku, dlaczego niebo jest niebieskie, a zachody słońca czerwone.",
    "code": "Write a Python class for an LRU cache with get and put in O(1), then a short test for it.",
}


def swap():
    return float(subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.split("used = ")[1].split("M")[0])


SWAP0 = swap()


def guard():
    if swap() > SWAP0 + 512:
        sys.exit(f"stopped: swap grew from {SWAP0:.0f} to {swap():.0f} MB")


def load(path):
    cfg = json.loads((path / "config.json").read_text())
    m = qwen4.Model(config.ModelArgs.from_dict({"model_type": "qwen4_exp", "text_config": cfg["text_config"]}))
    w = {}
    for f in sorted(glob.glob(str(path / "model-*.safetensors"))):
        w |= mx.load(f)
    n = len(w)
    w = m.sanitize(w)
    q = cfg["quantization"]
    nn.quantize(m, group_size=q["group_size"], bits=q["bits"], class_predicate=lambda p, l: hasattr(l, "to_quantized") and f"{p}.scales" in w)
    m.load_weights(list(w.items()), strict=True)
    m.eval()
    w.clear()
    for i, (_, p) in enumerate(tree_flatten(m.parameters())):  # one after another: a small peak
        mx.eval(p)
        if i % 40 == 0:
            guard()
    guard()
    print(f"{n} arrays, {mx.get_active_memory() / 1e9:.1f} GB in use, peak {mx.get_peak_memory() / 1e9:.1f} GB, swap {SWAP0:.0f} -> {swap():.0f} MB", flush=True)
    return m


def digest(h, a):
    h.update(np.array(a.view({1: mx.uint8, 2: mx.uint16, 4: mx.uint32, 8: mx.uint64}[a.itemsize])).tobytes())


def main():
    m, tok = load(Path(sys.argv[1])), load_tokenizer(Path(sys.argv[1]))
    layers = m.layers
    gates = [(l.mlp.gate.weight, l.mlp.gate.weight.astype(mx.float32)) for l in layers]
    mx.eval(gates)
    print("the kernels support this model:", supported(m.model), "| n-gram layers:", [i for i, l in enumerate(layers) if l.ple is not None])
    arms = {"stock": (None, 0), "kernels": (Step(r26_moe.block, True), 0), "kernels +gate32": (Step(r26_moe.block, True), 1)}
    text = (ROOT / "docs/RESULTS.md").read_text() + (ROOT / "docs/RESEARCH.md").read_text()
    long = tok.decode(tok.encode(text)[:4000]) + "\n\nSummarize the main results of this document."
    prompts = {k: tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True) for k, q in (QUESTIONS | {"long": long}).items()}

    def use(arm):
        step, g32 = arms[arm]
        qwen4.Qwen4ExpModel.__call__ = (lambda self, *a, **k: step(self, *a, **k)) if step else stock_model
        for l, g in zip(layers, gates):
            l.mlp.gate.weight = g[g32]

    def prefill(ids):
        use("stock")
        cache = make_prompt_cache(m)
        for i in range(0, len(ids) - 1, 512):
            mx.eval(m.model(mx.array(ids[i : min(i + 512, len(ids) - 1)])[None], cache=cache))
        return cache

    def go(arm, ids, start, n, keep=False):
        use(arm)
        cache, toks, h = copy.deepcopy(start), [], hashlib.sha256()
        for i, (t, lp) in enumerate(generate_step(mx.array(ids[-1:]), m, max_tokens=n, prompt_cache=cache)):
            if i == 0:
                t0 = time.perf_counter()
            toks.append(t)
            if keep:
                digest(h, lp)
        ms, c = (time.perf_counter() - t0) / (n - 1) * 1e3, hashlib.sha256()
        if keep:
            for _, a in tree_flatten([c_.state for c_ in cache]):
                if isinstance(a, mx.array):
                    digest(c, a)
        guard()
        return (toks, h.hexdigest(), c.hexdigest()) if keep else ms

    out = {"mlx": mx.__version__, "tokens": N, "context": {k: len(v) for k, v in prompts.items()}}
    with wired_limit(m, [generation_stream]):
        if sys.argv[3] == "bits":
            for k, ids in prompts.items():
                start = prefill(ids)
                ref = go("stock", ids, start, N, True)
                again = go("stock", ids, start, N, True)
                r = {"stock repeats itself": again == ref}
                for arm in list(arms)[1:]:
                    b = go(arm, ids, start, N, True)
                    r[arm] = {"tokens": b[0] == ref[0], "log-probabilities": b[1] == ref[1], "caches": b[2] == ref[2]}
                out[k] = r
                print(f"{k}, context {len(ids)}: {r}", flush=True)
                print("   ", repr(tok.decode(ref[0])[:160]), flush=True)
        else:
            for k in ("english", "long"):
                ids, ms = prompts[k], {a: [] for a in arms}
                start = prefill(ids)
                for r in range(ROUNDS + 1):
                    for a in list(arms)[:: 1 if r % 2 else -1]:
                        t = go(a, ids, start, N if r else 16)
                        if r:
                            ms[a].append(t)
                out[k] = ms
                for a, v in ms.items():
                    print(f"{k:8s}{len(ids):5d}  {a:16s}{statistics.median(v):7.2f} ms ({min(v):.2f} to {max(v):.2f})  {1e3 / statistics.median(v):5.1f} tok/s  same-round {statistics.median(s / x for s, x in zip(ms['stock'], v)):.3f}x", flush=True)
    used = {a: len(s.params) for a, (s, _) in arms.items() if s}  # layers that really took the fast path
    print("layers on the fast path:", used)
    assert all(v == len(layers) for v in used.values())
    out |= {"fast_layers": used, "peak_gb": mx.get_peak_memory() / 1e9, "swap_mb": [SWAP0, swap()]}
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print(f"peak {out['peak_gb']:.1f} GB, swap {SWAP0:.0f} -> {swap():.0f} MB")


if __name__ == "__main__":
    main()
