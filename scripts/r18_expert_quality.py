"""Round 18: what does reading fewer expert bytes cost in quality? Layer-by-layer forward pass (see r18_collect.py).

Every variant keeps the router and the stock kernels and changes only the experts of the lowest router rank:
  drop n     the n lowest-ranked experts of each token are not used, the other scores are renormalised
  2bit n     the n lowest-ranked experts use only the upper 2 bits of their 4-bit codes (a bit-plane layout would
  3bit n     read (2 + 0.5) / 4.5 = 56% of the bytes; upper 3 bits: 78%)
Reported against the stock forward pass on the same tokens: NLL, top-1 agreement, mean KL.

    cd <mlx-lm checkout> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> out.json
"""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.utils import load_model, load_tokenizer

sys.argv, argv = [sys.argv[0], "unused"], sys.argv
SNAP = next(Path("~/.cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots").expanduser().iterdir())
LAB = Path(__file__).resolve().parent.parent
TEXTS = [Path("README.md"), Path("mlx_lm/generate.py"), LAB / "docs/WYJASNIENIE.md"]
T = 512
VARIANTS = [("stock", 0), ("drop", 1), ("drop", 2), ("drop", 3), ("2bit", 2), ("2bit", 4), ("2bit", 6), ("2bit", 8), ("3bit", 4), ("3bit", 8)]
SAVED = {"stock": 0.0, "drop": 1.0, "2bit": 2 / 4.5, "3bit": 1 / 4.5}
MASK = {"2bit": (0xCCCCCCCC, 1.5), "3bit": (0xEEEEEEEE, 0.5)}


def moe(mlp, x, kind, n):
    p = mx.softmax(mlp.gate(x), axis=-1, precise=True)
    k = mlp.top_k
    inds = mx.argpartition(p, kth=-k, axis=-1)[..., -k:]
    order = mx.argsort(-mx.take_along_axis(p, inds, -1), axis=-1)
    inds = mx.take_along_axis(inds, order, -1)
    s = mx.take_along_axis(p, inds, -1)
    if kind == "drop":
        inds, s = inds[..., : k - n], s[..., : k - n]
    s = s / s.sum(-1, keepdims=True)
    y = mlp.switch_mlp(x, inds)
    if kind in MASK:
        glu, (mask, mid) = mlp.switch_mlp, MASK[kind]
        saved = {}
        for name in ("gate_proj", "up_proj", "down_proj"):
            q = glu[name]
            saved[name] = (q.weight, q.biases)
            q.weight, q.biases = q.weight & mx.array(mask, mx.uint32), q.biases + mid * q.scales
        low = glu(x, inds)
        for name, (w, b) in saved.items():
            glu[name].weight, glu[name].biases = w, b
        y = mx.concatenate([y[..., : k - n, :], low[..., k - n :, :]], axis=-2)
    return (y * s[..., None]).sum(-2).astype(x.dtype)


def main():
    mx.set_cache_limit(128 << 20)
    t0 = time.perf_counter()
    model, _ = load_model(SNAP, lazy=True)
    model.eval()
    tok = load_tokenizer(SNAP)
    ids = mx.array([tok.encode(p.read_text())[:T] for p in TEXTS])
    h0 = model.model.embed_tokens(ids)
    mask = create_attention_mask(h0, None)
    hs = [h0 for _ in VARIANTS]
    for i in range(len(model.model.layers)):
        layer = model.model.layers[i]
        for v, (kind, n) in enumerate(VARIANTS):
            a = hs[v] + layer.self_attn(layer.input_layernorm(hs[v]), mask, None)
            hs[v] = a + moe(layer.mlp, layer.post_attention_layernorm(a), kind, n)
            mx.eval(hs[v])
        model.model.layers[i] = None
        del layer
        mx.clear_cache()
    hs = [model.model.norm(h) for h in hs]
    mx.eval(hs)
    acc = [dict(nll=0.0, agree=0.0, kl=0.0) for _ in VARIANTS]
    count = 0
    for b in range(len(TEXTS)):
        for a in range(0, T - 1, 64):
            t = ids[b, a + 1 : a + 65]
            m = t.size
            ref = None
            for v in range(len(VARIANTS)):
                lp = model.lm_head(hs[v][b, a : a + m]).astype(mx.float32)
                lp = lp - mx.logsumexp(lp, -1, keepdims=True)
                ref = lp if ref is None else ref
                acc[v]["nll"] -= mx.take_along_axis(lp, t[:, None], -1).sum().item()
                acc[v]["agree"] += (lp.argmax(-1) == ref.argmax(-1)).sum().item()
                acc[v]["kl"] += (mx.exp(ref) * (ref - lp)).sum().item()
            count += m
    out = []
    for (kind, n), r in zip(VARIANTS, acc):
        r = {"variant": f"{kind} {n}", "expert_bytes_saved": round(SAVED[kind] * n / 8, 3)} | {k: round(x / count, 4) for k, x in r.items()}
        out.append(r)
        print(r)
    json.dump({"tokens": count, "results": out}, open(argv[1], "w"), indent=1)
    print(f"{time.perf_counter() - t0:.0f} s, peak {mx.get_peak_memory() / 1e9:.2f} GB")


main()
