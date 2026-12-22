"""Round 24: the single-chat stack on the FULL Qwen3-30B-A3B-4bit (backlog #26). One process, ~23 GB.

Every token of an ordinary answer, one chat, greedy generate_step; the prompt is processed once and not timed. Arms:
  stock        mlx-lm main
  exact        fused expert kernels (#2053) + fused router (#2054) + no MB limit per Metal command buffer
  exact+head   the same + the lm_head shortcut of round 18 (approximate in theory, reranks with the real rows)
  skip         exact, but the experts skip weakly gated neurons (60% of up, 40% of down read)
  skip+head    all of it
The skipping thresholds are fixed per layer and come from 3 x 512 tokens of other documents than the prompts.
Part "text": answers of all arms to 3 prompts, with their NLL under the stock model. Part "tasks": 12 questions with
one right number.

    cd <checkout of mlx-lm#2053> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> <softmax_topk.py of #2054> <r18.npz> out.json text|tasks
"""

import contextlib
import importlib.util
import json
import re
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
from mlx_lm.models.qwen3_moe import Qwen3MoeSparseMoeBlock as Block
from mlx_lm.models.switch_layers import SwitchGLU

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from r21_sparse_kernels import gate_up, sparse_combine, transpose_down

spec = importlib.util.spec_from_file_location("softmax_topk", sys.argv[1])
router = importlib.util.module_from_spec(spec)
spec.loader.exec_module(router)
head = {}
exec((HERE / "r19_head_cut.py").read_text().rsplit("\nmain()", 1)[0], head)  # the Shortcut class

N, ROUNDS, UP, DOWN = 128, 5, 0.6, 0.4
pr2053, stock_block, T, THR, KEPT = SwitchGLU.combine, Block.__call__, {}, {}, []
PROMPTS = {
    "english": "Why do leaves change colour in autumn? Explain it to a curious ten-year-old.",
    "code": "Write a Python function that merges overlapping intervals, with a docstring and three tests.",
    "polish": "Opisz krótko, jak przygotować się do pierwszego maratonu. Podaj plan na trzy miesiące.",
}
TASKS = [
    ("A shop sells pens at 3 dollars and notebooks at 7 dollars. Ann buys 4 pens and 5 notebooks. How much does she pay?", 47),
    ("A train travels 210 km in 3 hours. How many km does it travel in 5 hours at the same speed?", 350),
    ("What is 17 * 23?", 391),
    ("Tom has 48 apples. He gives a quarter to Eva and then half of the rest to Jan. How many apples does he have left?", 18),
    ("What is the sum of the integers from 1 to 40?", 820),
    ("A rectangle has a perimeter of 36 and a width of 7. What is its area?", 77),
    ("How many prime numbers are there between 10 and 40?", 8),
    ("A price of 80 is raised by 25% and then lowered by 10%. What is the final price?", 90),
    ("Solve for x: 5x - 12 = 3x + 18.", 15),
    ("What is the remainder when 1234 is divided by 7?", 2),
    ("Three workers paint a house in 8 days. How many days do 4 workers need at the same pace?", 6),
    ("What does this Python code print? print(sum(i * i for i in range(1, 8) if i % 2))", 84),
]


def swap_gb():
    return float(re.search(r"used = ([\d.]+)M", subprocess.check_output(["sysctl", "vm.swapusage"], text=True))[1]) / 1e3


def stock(self, x, inds, scores):
    return (self(x, inds) * scores[..., None]).sum(axis=-2)


def record(self, x, inds, scores):
    xx = x[..., None, None, :]
    g = nn.silu(self.gate_proj(xx, inds)[..., 0, :]) * scores[..., None]
    a, h = mx.abs(g.astype(mx.float32)).flatten(), mx.abs((g * self.up_proj(xx, inds)[..., 0, :]).astype(mx.float32)).flatten()
    tn = mx.sort(a)[int((1 - UP) * a.size)]
    THR[id(self)] = tn[None], mx.sort(mx.where(a >= tn, h, 0))[int((1 - DOWN) * a.size)][None]
    mx.eval(THR[id(self)])
    return stock(self, x, inds, scores)


def skip(self, x, inds, scores):
    if x.size != x.shape[-1]:
        return stock(self, x, inds, scores)
    return sparse_combine(self, T[id(self)], THR[id(self)][0], x, inds, scores, THR[id(self)][1])


def count(self, x, inds, scores):
    if x.size == x.shape[-1]:
        h = gate_up(self, x, inds, scores, THR[id(self)][0])
        KEPT.append(mx.stack([(h != 0).mean(), (mx.abs(h.astype(mx.float32)) > THR[id(self)][1]).mean()]))
    return skip(self, x, inds, scores)


def fused_router_block(self, x):
    if x.size != x.shape[-1]:
        return stock_block(self, x)
    inds, scores = router.softmax_topk(self.gate(x), top_k=self.top_k, normalize=True)
    return self.switch_mlp.combine(x, inds, scores).astype(x.dtype)


ARMS = {"stock": (stock, False, False), "exact": (pr2053, True, False), "exact+head": (pr2053, True, True), "skip": (skip, True, False), "skip+head": (skip, True, True)}


def main():
    t_start, swap0 = time.time(), swap_gb()
    mx.set_cache_limit(256 << 20)
    model, tok = load("mlx-community/Qwen3-30B-A3B-4bit", lazy=True)
    mx.eval(model.parameters())
    texts = (Path("README.md"), Path("mlx_lm/generate.py"), HERE.parent / "docs/WYJASNIENIE.md")
    SwitchGLU.combine = record
    mx.eval(model(mx.array([tok.encode(p.read_text())[:512] for p in texts]))[:, -1])
    for layer in model.model.layers:
        glu = layer.mlp.switch_mlp
        T[id(glu)] = transpose_down(glu.down_proj)
    z = np.load(sys.argv[2])
    heads = {False: model.lm_head}
    heads[True] = head["Shortcut"](model.lm_head, np.concatenate([z[f"hidden_{n}"] for n in ("english", "code", "polish")]).astype(np.float32), True)
    print(f"ready after {time.time() - t_start:.0f} s, {mx.get_active_memory() / 1e9:.1f} GB, swap {swap0:.1f} -> {swap_gb():.1f} GB", flush=True)
    if swap_gb() > swap0 + 1:
        sys.exit("swap grows, stopping")

    def use(arm):
        SwitchGLU.combine, fast, short = ARMS[arm]
        Block.__call__, model.lm_head = fused_router_block if fast else stock_block, heads[short]
        return mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER=100000) if fast else contextlib.nullcontext()

    def chat(text):
        return tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False)

    def prefill(ids):
        cache = make_prompt_cache(model)
        with use("stock"):
            mx.eval(model.model(mx.array(ids[:-1])[None], cache=cache))
        return cache

    def answer(arm, ids, cache, n, stop):
        base, out = cache[0].offset, []
        with use(arm):
            for t, _ in generate_step(mx.array(ids[-1:]), model, max_tokens=n, prompt_cache=cache):
                if not out:
                    t0 = time.perf_counter()
                if stop and int(t) in tok.eos_token_ids:
                    break
                out.append(int(t))
            ms = (time.perf_counter() - t0) / max(len(out) - 1, 1) * 1e3
        trim_prompt_cache(cache, cache[0].offset - base)
        return out, ms

    res = {"mlx": mx.__version__, "tokens": N, "speed": {}}
    long = Path("mlx_lm/server.py").read_text()
    long = tok.decode(tok.encode(long)[:4000])
    with wired_limit(model, [generation_stream]):
        ids = chat(PROMPTS["english"])
        cache = prefill(ids)
        ARMS["count"] = (count, False, False)
        answer("count", ids, cache, 32, False)
        res["read_up_down"] = [round(v, 3) for v in mx.stack(KEPT).mean(0).tolist()]
        print("read from up / down on the answer:", res["read_up_down"])
        del ARMS["count"]
        for name, text in (("short", PROMPTS["english"]), ("long", long + "\n\nExplain in detail what this file does.")):
            ids = chat(text)
            cache, ms = prefill(ids), {a: [] for a in ARMS}
            for r in range(ROUNDS + 1):
                for a in list(ARMS)[:: 1 if r % 2 else -1]:
                    t = answer(a, ids, cache, N, False)[1]
                    if r:
                        ms[a].append(t)
            med = {a: statistics.median(v) for a, v in ms.items()}
            res["speed"][name] = {"context": len(ids)} | {a: {"ms": round(med[a], 3), "min": round(min(v), 3), "max": round(max(v), 3), "vs_stock": round(med["stock"] / med[a], 3)} for a, v in ms.items()}
            print(f"{name}, context {len(ids)}: " + "  ".join(f"{a} {med[a]:.2f} ms ({med['stock'] / med[a]:.2f}x)" for a in ARMS), flush=True)
        if sys.argv[4] == "text":
            res["text"] = {}
            for name, text in PROMPTS.items():
                ids = chat(text)
                cache, row = prefill(ids), {}
                for a in ARMS:
                    out = answer(a, ids, cache, 260, True)[0]
                    use("stock")
                    lp = nn.log_softmax(model(mx.array(ids + out)[None])[0, len(ids) - 1 : -1].astype(mx.float32), -1)
                    nll = -mx.take_along_axis(lp, mx.array(out)[:, None], -1).mean().item()
                    ref = row["stock"]["ids"] if row else out
                    same = next((i for i, (p, q) in enumerate(zip(out, ref)) if p != q), min(len(out), len(ref)))
                    row[a] = {"nll_under_stock": round(nll, 4), "same_as_stock_until": same, "n": len(out), "text": tok.decode(out), "ids": out}
                    print(f"  {name:8s}{a:11s} n {len(out)}  identical for {same}  NLL under stock {nll:.3f}", flush=True)
                res["text"][name] = {a: {k: v for k, v in r.items() if k != "ids"} for a, r in row.items()}
        else:
            res["tasks"] = {a: [] for a in ("stock", "exact", "skip+head")}
            for q, right in TASKS:
                ids = chat(q + " Think briefly. End with a line 'Answer: <number>'.")
                cache = prefill(ids)
                for a in res["tasks"]:
                    txt = tok.decode(answer(a, ids, cache, 220, True)[0])
                    m = re.findall(r"Answer:\D*?(-?[\d,]+(?:\.\d+)?)", txt)
                    res["tasks"][a].append({"right": right, "got": m[-1] if m else None, "ok": bool(m) and float(m[-1].replace(",", "")) == right, "text": txt})
            print("right answers of 12:", {a: sum(r["ok"] for r in v) for a, v in res["tasks"].items()})
    res["peak_gb"] = round(mx.get_peak_memory() / 1e9, 2)
    json.dump(res, open(sys.argv[3], "w"), indent=1, ensure_ascii=False)
    print(f"peak {res['peak_gb']} GB, swap {swap0:.1f} -> {swap_gb():.1f} GB, {time.time() - t_start:.0f} s")


main()
