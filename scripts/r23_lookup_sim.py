"""Round 23: would guessing tokens from the context pay off for ONE chat on an MoE model? Simulation, no GPU.

Prompt-lookup: the last n tokens (4, then 3, then 2) are searched in the context; the tokens after the latest match
are the guess; the model checks them in one step of T tokens and keeps the correct prefix, so the output is exact.
The "model output" is a real text (an upper bound on realism: a real model may write something else):
  edit    a file of mlx-lm before a commit is the prompt, the file after the commit is the answer (a coding agent)
  prose   a document is continued with no copy of the answer in the prompt
Step costs: runs/r23/step_cost_*.json (r23_step_cost.py, the 2.4 GB stand-in), linear between measured T.
Policy: the guess length with the most expected tokens per ms, from a
running hit rate per match length; no guess when none pays.

    cd <mlx-lm checkout> && python <this file> out.json
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

LAB = Path(__file__).resolve().parent.parent
SNAP = next(Path("~/.cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots").expanduser().iterdir())
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout
STEP = [json.loads((LAB / f"runs/r23/step_cost_{i}.json").read_text()) for i in (1, 2)]
PLAIN = float(np.mean([s["plain"] for s in STEP]))  # ms per token of plain decoding, which prepares the next step while the GPU works
COST = {b: {T: float(np.mean([s[a][T] for s in STEP])) for T in STEP[0][a]} for a, b in (("stock", "stock"), ("pr2044", "kernels"))}
COST |= {f"{a} async": {**c, "1": PLAIN} for a, c in list(COST.items())}  # if a step without a guess could stay asynchronous


def cases():
    out = []
    for path in ("mlx_lm/generate.py", "mlx_lm/server.py", "mlx_lm/utils.py", "mlx_lm/convert.py", "tests/test_generate.py", "mlx_lm/tuner/trainer.py"):
        c = git("log", "--format=%h", "-n", "2", "upstream/main", "--", path).split()
        if len(c) == 2:
            try:
                out.append(("edit", path, git("show", f"{c[0]}~1:{path}"), git("show", f"{c[0]}:{path}")))
            except subprocess.CalledProcessError:
                pass
    for p in (Path("README.md"), Path("mlx_lm/LORA.md"), LAB / "docs/thesis/rozdzial2_podstawy.md"):
        t = p.read_text()
        out.append(("prose", p.name, t[: len(t) // 2], t[len(t) // 2 :]))
    return out


def simulate(prompt, answer, cost, lengths, step=None):
    seq, index, end = list(prompt), {}, len(prompt) + len(answer)
    full = prompt + answer
    for n in (2, 3, 4):
        for i in range(len(prompt) - n):  # the last n-gram has no known next token yet
            index[tuple(prompt[i : i + n])] = i + n
    ms = steps = 0
    rate = {2: 0.3, 3: 0.4, 4: 0.6, 8: 0.8, 16: 0.9}  # running chance that a guessed token is right, per length of the match
    pos = len(prompt)
    ts = np.arange(1, max(lengths) + 2)
    c = np.interp(ts, [int(t) for t in cost], list(cost.values()))
    while pos < end:
        guess, hit = [], 0
        for n in (4, 3, 2):
            j = index.get(tuple(full[pos - n : pos]))
            if j is not None and j < pos:
                guess, m = full[j : min(j + max(lengths), pos)], n
                while m < 16 and j - m > 0 and full[j - m - 1] == full[pos - m - 1]:
                    m += 1
                hit = max(b for b in rate if b <= m)
                break
        T = 1
        if hit:
            p = rate[hit]
            best = 1 / c[0]
            for l in lengths:
                l = min(l, len(guess))
                gain = sum(p**i for i in range(l + 1)) / c[l]
                if l and gain > best:
                    best, T = gain, l + 1
        ok = 0
        while ok < T - 1 and pos + ok < end and guess[ok] == full[pos + ok]:
            ok += 1
        if hit:  # learn from every checked token; without a guess, from the one real token (free)
            seen = [True] * ok + [False] * (ok < T - 1) if T > 1 else [guess[0] == full[pos]]
            for right in seen:
                rate[hit] += 0.05 * (right - rate[hit])
        new = min(ok + 1, end - pos)
        if step:
            step([full[pos - 1], *guess[: T - 1]], T - 1 - ok)
        ms, steps = ms + c[T - 1], steps + 1
        for q in range(pos - 1, pos + new - 1):
            for n in (2, 3, 4):
                index[tuple(full[q - n + 1 : q + 1])] = q + 1
        pos += new
    return ms / len(answer), len(answer) / steps


def main():
    tok, res = AutoTokenizer.from_pretrained(SNAP), []
    for kind, name, prompt, answer in cases():
        a, b = tok.encode(prompt), tok.encode(answer)[:6000]
        a = a[:12000] if kind == "edit" else a[-12000:]
        row = {"kind": kind, "text": name, "answer_tokens": len(b)}
        for arm, cost in COST.items():
            for label, lengths in (("up to 7", (1, 2, 3, 5, 7)), ("up to 31", (1, 2, 3, 5, 7, 11, 15, 23, 31))):
                ms, per = simulate(a, b, cost, lengths)
                row[f"{arm} {label}"] = {"ms_per_token": round(float(ms), 2), "speedup": round(float(PLAIN / ms), 2), "tokens_per_step": round(per, 2)}
        res.append(row)
        print(f"{kind:6s}{name:26s}{len(b):5d}  " + "  ".join(f"{k}: {v['speedup']:.2f}x" for k, v in row.items() if isinstance(v, dict) and "31" in k))
    for kind in ("edit", "prose"):
        rows = [r for r in res if r["kind"] == kind]
        for k in (k for k, v in rows[0].items() if isinstance(v, dict)):
            tot = sum(r["answer_tokens"] for r in rows)
            print(f"{kind:6s}{k:24s}{PLAIN * tot / sum(r[k]['ms_per_token'] * r['answer_tokens'] for r in rows):.2f}x")
    json.dump(res, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
