"""Round 19: end-to-end single-stream decode with the lm_head shortcut of round 18, on the full model.

All arms run through mlx-lm's own generate_step (greedy), in one process, interleaved:
  stock    unchanged
  dropin   lm_head returns full-size logits, -inf outside the listed rows (works with any mlx-lm code)
  direct   lm_head returns only the listed rows' logits and the sampler maps back to token ids
  nohead   lm_head is skipped and the stock answer is replayed: the bound for any output-layer shortcut
host_ms: per token, time the main thread spends building the graph and in mx.async_eval; the rest of the token
it waits for the GPU.
Env: ARMS, ROUNDS, PROMPTS (comma-separated names).
Basis: calibrated on r18.npz (3 documents), 512 directions, threshold = 256th best block.
Decode speed excludes the prompt. The prompt is processed once and the cache is trimmed between runs.
Free-running agreement: tokens before the first difference from stock, with the stock log-probability gap there.

    cd <mlx-lm checkout> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> <calibration.npz> out.json
"""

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
from mlx_lm import load
from mlx_lm.generate import generate_step, generation_stream, wired_limit
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

LAB = Path(__file__).resolve().parent.parent
MODEL = "mlx-community/Qwen3-30B-A3B-4bit"
D_SCREEN, BLOCKS, CAP, CH, N, ROUNDS = 512, 256, 2048, 8192, 192, int(os.environ.get("ROUNDS", 4))
Q = dict(group_size=64, bits=4)
PROMPTS = {
    "english": "Explain in detail how a GPU executes a matrix multiplication, step by step.",
    "code": "Write a complete Python implementation of a red-black tree with insert, delete and search.",
    "polish": "Opowiedz szczegółowo o historii Krakowa od średniowiecza do dziś.",
    "long": (LAB / "docs/RESULTS.md").read_text(),
}

LIST = mx.fast.metal_kernel(
    name="r19_list",
    input_names=["s", "thr"],
    output_names=["cand", "count"],
    source="""
        uint i = thread_position_in_grid.x;
        if (s[i] >= thr[0]) {
            uint j = atomic_fetch_add_explicit(&count[0], 1, memory_order_relaxed);
            if (j < CAP) atomic_store_explicit(&cand[j], i, memory_order_relaxed);
        }
    """,
    atomic_outputs=True,
)


class Shortcut(nn.Module):
    def __init__(self, head, calibration, full):
        super().__init__()
        self._w, self._full, self.cand = [head.weight, head.scales, head.biases], full, None
        V, D = self._w[0].shape[0], calibration.shape[1]

        def rows(a):
            return mx.dequantize(*[p[a : a + CH] for p in self._w], **Q).astype(mx.float32)

        G = mx.zeros((D, D))
        for a in range(0, V, CH):
            G = G + rows(a).T @ rows(a)
            mx.eval(G)
        C = calibration.T @ calibration / len(calibration)
        C = C + 0.05 * np.trace(C) / D * np.eye(D)
        e, E = np.linalg.eigh(C)
        S, Si = (E * np.sqrt(e)) @ E.T, (E / np.sqrt(e)) @ E.T
        U = np.linalg.eigh(S @ np.array(G, np.float64) @ S)[1][:, ::-1][:, :D_SCREEN]
        P = mx.array((S @ U).astype(np.float32))
        parts = []
        for a in range(0, V, CH):
            parts.append(mx.quantize((rows(a) @ P).astype(mx.bfloat16), **Q))
            mx.eval(parts[-1])
        self._a = [mx.concatenate(p) for p in zip(*parts)]
        self._enc = mx.array((Si @ U).astype(np.float32)).astype(mx.bfloat16)
        self._v = V
        mx.eval(self._a, self._enc)

    def __call__(self, h):
        h = h[0, -1:]  # generate_step uses the last position only
        s = mx.quantized_matmul(h @ self._enc, *self._a, transpose=True, **Q).astype(mx.float32)[0]
        best = s.reshape(-1, 64).max(-1)
        thr = mx.sort(best)[best.size - BLOCKS][None]
        self.cand, _ = LIST(
            inputs=[s, thr], template=[("CAP", CAP)], grid=(self._v, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(CAP,), (1,)], output_dtypes=[mx.uint32, mx.uint32], init_value=0,
        )
        lg = mx.quantized_matmul(h, *[p[self.cand] for p in self._w], transpose=True, **Q)
        if self._full:
            lg = mx.put_along_axis(mx.full((1, self._v), -mx.inf, lg.dtype), self.cand[None], lg, axis=-1)
        return lg[None]


def swapouts():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return int(next(l for l in out.splitlines() if l.startswith("Swapouts")).split()[-1].rstrip("."))


host = 0.0


def timed_call(fn):
    def wrapper(*args, **kwargs):
        global host
        t = time.perf_counter()
        out = fn(*args, **kwargs)
        host += time.perf_counter() - t
        return out

    return wrapper


def main():
    global host
    mx.set_cache_limit(512 << 20)
    model, tok = load(MODEL)
    z = np.load(sys.argv[1])
    cal = np.concatenate([z[f"hidden_{n}"] for n in ("english", "code", "polish")]).astype(np.float32)
    stock = model.lm_head
    dropin = Shortcut(stock, cal, True)
    direct = Shortcut(stock, cal, False)
    direct._a, direct._enc = dropin._a, dropin._enc

    def pick(lp):  # lowest token id among equal maxima, like argmax over the full vocabulary
        return mx.where(lp == lp.max(-1, keepdims=True), direct.cand, direct._v).min(-1)

    ref = []
    replayed = 0

    class NoHead(nn.Module):
        def __call__(self, h):
            return h[..., :64]

    def replay(lp):  # the stock token, but only after the last layer is done
        nonlocal replayed
        t = ref[min(replayed, N - 1)]
        replayed += 1
        return mx.array([t]) + (lp.max(-1) == mx.inf).astype(mx.int32)

    type(model).__call__ = timed_call(type(model).__call__)
    mx.async_eval = timed_call(mx.async_eval)
    arms = {"stock": (stock, None), "dropin": (dropin, None), "direct": (direct, pick), "nohead": (NoHead(), replay)}
    timed = os.environ.get("ARMS", "stock,dropin").split(",")

    hosts = {a: [] for a in arms}

    def run(arm, cache, last, keep):
        nonlocal replayed
        global host
        replayed = 0
        model.lm_head, sampler = arms[arm]
        base, toks, lps = cache[0].offset, [], []
        for t, lp in generate_step(mx.array([last]), model, max_tokens=N, sampler=sampler, prompt_cache=cache):
            if not toks:
                t0, host = time.perf_counter(), 0.0
            toks.append(t)
            if keep:
                lps.append(lp)
        dt = time.perf_counter() - t0
        hosts[arm].append(host / (N - 1) * 1e3)
        trim_prompt_cache(cache, cache[0].offset - base)
        return (N - 1) / dt, toks, lps

    out = []
    with wired_limit(model, [generation_stream]):
        for name, text in PROMPTS.items():
            if name not in os.environ.get("PROMPTS", name).split(","):
                continue
            if name == "long":
                text = tok.decode(tok.encode(text)[:4000]) + "\n\nSummarise this document in detail."
            ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False)
            cache = make_prompt_cache(model)
            for a in range(0, len(ids) - 1, 2048):
                model.model(mx.array(ids[a : min(a + 2048, len(ids) - 1)])[None], cache)
                mx.eval([c.state for c in cache])
            # round 0: untimed, keeps the stock log-probabilities for the comparison
            _, toks, lps = run("stock", cache, ids[-1], True)
            ref[:] = toks
            r = {"prompt": name, "context": len(ids), "eos_at": ref.index(tok.eos_token_id) if tok.eos_token_id in ref else None}
            for arm in timed[1:]:
                _, got, _ = run(arm, cache, ids[-1], False)
                i = next((i for i in range(N) if got[i] != ref[i]), None)
                r[f"{arm}_first_diff"] = i
                if i is not None:
                    r[f"{arm}_gap"] = round((lps[i][ref[i]] - lps[i][got[i]]).item(), 3)
            del lps
            tps, before = {a: [] for a in timed}, swapouts()
            for v in hosts.values():
                v.clear()
            for k in range(ROUNDS):
                for arm in timed[:: 1 if k % 2 == 0 else -1]:
                    tps[arm].append(run(arm, cache, ids[-1], False)[0])
            r |= {a: [round(v, 2) for v in t] for a, t in tps.items()}
            for a in timed[1:]:
                r[f"{a}_speedup"] = round(statistics.median(tps[a]) / statistics.median(tps["stock"]), 4)
            r["ms"] = {a: round(1e3 / statistics.median(tps[a]), 3) for a in timed}
            r["host_ms"] = {a: round(statistics.median(hosts[a]), 3) for a in timed}
            r["swapouts"] = swapouts() - before  # pages; not 0 = disturbed
            out.append(r)
            print(json.dumps(r), flush=True)
    json.dump({"mlx": mx.__version__, "tokens": N, "peak_gb": round(mx.get_peak_memory() / 1e9, 2), "results": out}, open(sys.argv[2], "w"), indent=1)
    print(f"peak {mx.get_peak_memory() / 1e9:.2f} GB")


main()
