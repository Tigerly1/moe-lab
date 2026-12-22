"""Round 21: what does skipping weakly gated neurons inside the chosen experts cost in quality?

An expert computes h_j = silu(gate_j . x) * (up_j . x) for F = 768 neurons, then y = sum_j h_j * down[:, j].
After the gate rows are read, |silu(gate_j . x)| is known. A neuron with a small one adds little, so its row of
`up` and its column of `down` need not be read. Importance of neuron j of expert e:
    a = score_e * |silu(g_ej)| * |up_ej| * |down_ej|      (row / column norms, computed once per layer)
Variants (all 8 experts stay, the router is stock):
  top f        the f * 8 * 768 most important neurons of the token are kept (up and down skip the rest)
  plain f      same, without the two norms
  two f g      up reads f; down then reads only the g most important by the real |h| (score * |h| * |down|)
  tau c        a >= c * sqrt(sum a^2) of the token: no sorting needed in a kernel; kept share is reported
Bytes saved are of the expert bytes: up = 1/3; down = 1/3, of which 8/9 are codes (scales and biases stay).
Layer-by-layer forward pass as in r18_expert_quality.py; no full model load.

    cd <mlx-lm checkout> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> out.json
"""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.utils import load_model, load_tokenizer

sys.argv, argv = [sys.argv[0], "unused"], sys.argv
SNAP = next(Path("~/.cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots").expanduser().iterdir())
LAB = Path(__file__).resolve().parent.parent
TEXTS = [Path("README.md"), Path("mlx_lm/generate.py"), LAB / "docs/WYJASNIENIE.md"]
T = 512
VARIANTS = [("stock",), ("top", 0.7), ("top", 0.5), ("top", 0.35), ("top", 0.25), ("plain", 0.5),
            ("two", 0.5, 0.25), ("two", 0.35, 0.2), ("tau", 0.004), ("tau", 0.008)]


def norms(glu):
    """|up row| and |down column| of every expert, a few experts at a time."""
    out = []
    for name, axis in (("up_proj", -1), ("down_proj", -2)):
        q, parts = glu[name], []
        for a in range(0, q.weight.shape[0], 8):
            w = mx.dequantize(q.weight[a : a + 8], q.scales[a : a + 8], q.biases[a : a + 8], group_size=64, bits=4)
            parts.append(mx.sqrt((w.astype(mx.float32) ** 2).sum(axis)))
            mx.eval(parts[-1])
        out.append(mx.concatenate(parts))
    return out


def keep_top(a, f):
    flat = a.flatten(-2)
    n = flat.shape[-1]
    thr = mx.sort(flat, -1)[..., n - round(f * n)]
    return a >= thr[..., None, None]


def moe(mlp, x, variant, nu, nd, stats):
    kind, *par = variant
    p = mx.softmax(mlp.gate(x), axis=-1, precise=True)
    k = mlp.top_k
    inds = mx.argpartition(p, kth=-k, axis=-1)[..., -k:]
    s = mx.take_along_axis(p, inds, -1)
    s = s / s.sum(-1, keepdims=True)
    glu = mlp.switch_mlp
    xe = x[..., None, None, :]
    g = nn.silu(glu.gate_proj(xe, inds))[..., 0, :]  # (B, T, k, F)
    h = g * glu.up_proj(xe, inds)[..., 0, :]
    if kind != "stock":
        a = s[..., None] * mx.abs(g).astype(mx.float32)
        if kind != "plain":
            a = a * nu[inds] * nd[inds]
        if kind == "tau":
            keep = a >= par[0] * mx.sqrt((a * a).sum((-2, -1), keepdims=True))
        else:
            keep = keep_top(a, par[0])
        up = keep.mean()
        if kind == "two":
            keep = keep & keep_top(s[..., None] * mx.abs(h).astype(mx.float32) * nd[inds] * keep, par[1])
        stats.append((up, keep.mean()))
        h = h * keep
    y = glu.down_proj(h[..., None, :], inds)[..., 0, :]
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
    stats = [[] for _ in VARIANTS]
    for i in range(len(model.model.layers)):
        layer = model.model.layers[i]
        nu, nd = norms(layer.mlp.switch_mlp)
        for v, variant in enumerate(VARIANTS):
            a = hs[v] + layer.self_attn(layer.input_layernorm(hs[v]), mask, None)
            hs[v] = a + moe(layer.mlp, layer.post_attention_layernorm(a), variant, nu, nd, stats[v])
            mx.eval(hs[v], stats[v])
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
            m, ref = t.size, None
            for v in range(len(VARIANTS)):
                lp = model.lm_head(hs[v][b, a : a + m]).astype(mx.float32)
                lp = lp - mx.logsumexp(lp, -1, keepdims=True)
                ref = lp if ref is None else ref
                acc[v]["nll"] -= mx.take_along_axis(lp, t[:, None], -1).sum().item()
                acc[v]["agree"] += (lp.argmax(-1) == ref.argmax(-1)).sum().item()
                acc[v]["kl"] += (mx.exp(ref) * (ref - lp)).sum().item()
            count += m
    out = []
    for variant, r, st in zip(VARIANTS, acc, stats):
        up = sum(s[0].item() for s in st) / len(st) if st else 1.0
        dn = sum(s[1].item() for s in st) / len(st) if st else 1.0
        r = {"variant": " ".join(map(str, variant)), "up_read": round(up, 3), "down_read": round(dn, 3),
             "expert_bytes_saved": round((1 - up + (1 - dn) * 8 / 9) / 3, 3)} | {k: round(x / count, 4) for k, x in r.items()}
        out.append(r)
        print(r)
    json.dump({"tokens": count, "results": out}, open(argv[1], "w"), indent=1)
    print(f"{time.perf_counter() - t0:.0f} s, peak {mx.get_peak_memory() / 1e9:.2f} GB")


main()
