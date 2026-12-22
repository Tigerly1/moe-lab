"""Round 23: does the simulation of r23_lookup_sim.py hold on the GPU? Wall clock, one chat, the 2.4 GB stand-in.

The stand-in writes nonsense, so the text is forced: the real answer decides which guesses are right. The rest is
real: search for the guess, forward pass over T tokens, argmax, eval, trim of the KV cache after wrong guesses.

    cd <checkout of mlx-lm#2044> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> out.json
"""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm.kernels.switch_glu_batch as sb
from mlx_lm import load
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

sys.path.insert(0, str(Path(__file__).parent))
from r23_lookup_sim import COST, PLAIN, cases, simulate

N, LENGTHS, real_load = 600, (1, 2, 3, 5, 7, 11, 15, 23, 31), sb.supported_load
mx.set_cache_limit(256 << 20)
model, tok = load("mlx-community/Qwen3-30B-A3B-4bit", lazy=True)
model.model.layers = model.model.layers[:4] * 12
mx.eval(model.parameters())
out = []
with wired_limit(model, [generation_stream]):
    for kind, name, prompt, answer in cases():
        if name not in ("mlx_lm/convert.py", "tests/test_generate.py", "README.md"):
            continue
        a, b = tok.encode(prompt)[:3000], tok.encode(answer)[:N]
        cache = make_prompt_cache(model)
        mx.eval(model(mx.array(a[:-1])[None], cache=cache))
        t = time.perf_counter()
        for _ in generate_step(mx.array(a[-1:]), model, max_tokens=len(b), prompt_cache=cache):
            pass
        row = {"kind": kind, "text": name, "tokens": len(b), "plain_ms": (time.perf_counter() - t) / len(b) * 1e3}
        trim_prompt_cache(cache, cache[0].offset - len(a) + 1)
        for arm in ("stock", "kernels", "kernels", "stock"):

            def step(tokens, wrong):
                mx.eval(mx.argmax(model(mx.array(tokens)[None], cache=cache), -1))
                trim_prompt_cache(cache, wrong)

            sb.supported_load = real_load if arm == "kernels" else lambda *a: False
            t = time.perf_counter()
            sim, per = simulate(a, b, COST[arm], LENGTHS, step)
            row.setdefault(f"{arm}_ms", []).append((time.perf_counter() - t) / len(b) * 1e3)
            row[f"{arm}_sim_ms"] = float(sim)
            trim_prompt_cache(cache, cache[0].offset - len(a) + 1)
        out.append(row)
        s, k = (min(row[f"{x}_ms"]) for x in ("stock", "kernels"))
        print(f"{kind} {name}: plain {row['plain_ms']:.2f}  guess+stock {s:.2f} (sim {row['stock_sim_ms']:.2f}, {row['plain_ms'] / s:.2f}x)  guess+pr2044 {k:.2f} (sim {row['kernels_sim_ms']:.2f}, {row['plain_ms'] / k:.2f}x)")
json.dump(out, open(sys.argv[1], "w"), indent=1)
