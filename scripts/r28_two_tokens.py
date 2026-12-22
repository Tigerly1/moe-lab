"""Round 28 probe: one step with 2 to 4 tokens on the full Qwen4 against one-token steps. Stock code, synchronous steps.

Two questions for guessing tokens (prompt lookup, MTP): what does a wider step cost, and are its bits those of
one-token steps? If not, plain greedy text cannot be reproduced exactly without new kernels.

    cd <mlx-lm main checkout> && PYTHONPATH=. python <this file> <model folder> out.json
"""

import copy
import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.generate import generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen4_exp import model as qwen4

sys.path.insert(0, str(Path(__file__).parent))
import r26_moe
from r26_model import Step, stock_model
from r27_full_qwen4 import guard, load, load_tokenizer

STEPS, ROUNDS = 24, 4


def main():
    m, tok = load(Path(sys.argv[1])), load_tokenizer(Path(sys.argv[1]))
    ids = tok.encode((Path(__file__).parent.parent / "docs/RESULTS.md").read_text())[:400]
    step = Step(r26_moe.block, True)
    start = make_prompt_cache(m)
    mx.eval(m.model(mx.array(ids[:200])[None], cache=start))

    def use(fused):
        qwen4.Qwen4ExpModel.__call__ = (lambda self, *a, **k: step(self, *a, **k)) if fused else stock_model

    def run(width, fused, n):
        use(fused)
        cache, rows, ms = copy.deepcopy(start), [], []
        for i in range(n):
            x = mx.array(ids[200 + i * width : 200 + (i + 1) * width])[None]
            t0 = time.perf_counter()
            y = m(x, cache=cache)
            mx.eval(y)
            ms.append((time.perf_counter() - t0) * 1e3)
            rows.append(y[0])
        guard()
        return statistics.median(ms[4:]), mx.concatenate(rows).astype(mx.float32)

    out = {"ms": {}, "same_bits": {}, "relative_error": {}, "same_top": {}}
    arms = {"kernels, 1": (1, True), "stock, 1": (1, False), "stock, 2": (2, False), "stock, 3": (3, False), "stock, 4": (4, False)}
    with wired_limit(m, [generation_stream]):
        for r in range(ROUNDS + 1):
            for a in list(arms)[:: 1 if r % 2 else -1]:
                t, _ = run(*arms[a], STEPS)
                if r:
                    out["ms"].setdefault(a, []).append(t)
        ref = run(1, False, 48)[1]
        for w in (2, 3, 4):
            y = run(w, False, 48 // w)[1]
            out["same_bits"][w] = mx.array_equal(y, ref).item()
            out["relative_error"][w] = (mx.linalg.norm(y - ref) / mx.linalg.norm(ref)).item()
            out["same_top"][w] = (y.argmax(-1) == ref.argmax(-1)).sum().item()
    base = statistics.median(out["ms"]["kernels, 1"])
    for a, v in out["ms"].items():
        print(f"{a:12s}{statistics.median(v):7.2f} ms ({min(v):.2f} to {max(v):.2f})  {statistics.median(v) / base:.2f}x the fused one-token step")
    print({k: out[k] for k in ("same_bits", "relative_error", "same_top")}, "of 48")
    json.dump(out, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
