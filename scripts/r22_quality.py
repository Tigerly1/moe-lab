"""Round 22: two ways to lose less when neurons are skipped, with fixed per-layer thresholds (as r21_threshold_quality.py).

A variant is {"n": f, "d": g, "mean": 1}:
  n      share of neurons whose up row is read (score * |silu(gate)| above a threshold)
  d      share of neurons whose down column is read; chosen among the first by the real value score * |silu(gate) * up|
         (absent: every neuron that passed the first threshold)
  mean   the average output lost by skipping, one vector per expert from the calibration texts, is added back
Thresholds and means come from 3 texts, the result from 3 others. Layer by layer, no full model load.

    cd <mlx-lm checkout> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> out.json '[{"n": 0.5}, ...]' [set2]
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
CAL = [Path("README.md"), Path("mlx_lm/generate.py"), LAB / "docs/WYJASNIENIE.md"]
TEXTS = [Path("mlx_lm/LORA.md"), Path("mlx_lm/server.py"), sorted((LAB / "docs/thesis").glob("rozdzial1*"))[0]]
if argv[3:] == ["set2"]:  # a second held-out set
    TEXTS = [LAB / "docs/RESULTS.md", Path("mlx_lm/kernels/switch_glu_batch.py"), sorted((LAB / "docs/thesis").glob("rozdzial2*"))[0]]
T = 512
VARIANTS = [{}] + json.loads(argv[2])
MB = {"gate": 7.08, "up": 7.08, "down": 7.08, "qkv": 5.9, "o": 4.72}  # weight MB read per layer and token


def experts(mlp, x):
    """Router and the part before down_proj: ids, scores, first importance a, h."""
    p = mx.softmax(mlp.gate(x), axis=-1, precise=True)
    k = mlp.top_k
    inds = mx.argpartition(p, kth=-k, axis=-1)[..., -k:]
    s = mx.take_along_axis(p, inds, -1)
    s = s / s.sum(-1, keepdims=True)
    xe = x[..., None, None, :]
    g = nn.silu(mlp.switch_mlp.gate_proj(xe, inds))[..., 0, :]
    h = g * mlp.switch_mlp.up_proj(xe, inds)[..., 0, :]
    return inds, s, s[..., None] * mx.abs(g).astype(mx.float32), h


def down(mlp, h, inds):
    return mlp.switch_mlp.down_proj(h[..., None, :], inds)[..., 0, :]


def mask_of(a, h, s, tn, td):
    m1 = a >= tn
    return m1, (m1 if td is None else m1 & (s[..., None] * mx.abs(h).astype(mx.float32) >= td))


def calibrate(mlp, x, variant):
    """Thresholds and the per-expert mean of the lost output (score factored out)."""
    if not variant:
        return None
    inds, s, a, h = experts(mlp, x)
    srt = mx.sort(a.flatten())
    tn, td, mean = srt[int((1 - variant["n"]) * srt.size)], None, None
    if "d" in variant:
        b = mx.sort(mx.where(a >= tn, s[..., None] * mx.abs(h).astype(mx.float32), 0).flatten())
        td = b[int((1 - variant["d"]) * b.size)]
    if "mean" in variant:
        lost = down(mlp, mx.where(mask_of(a, h, s, tn, td)[1], 0, h), inds).astype(mx.float32).reshape(-1, x.shape[-1])
        e, E = inds.flatten(), mlp.gate.weight.shape[0]
        n = mx.zeros(E).at[e].add(mx.ones(e.size))
        mean = mx.zeros((E, x.shape[-1])).at[e].add(lost) / (n[:, None] + 4)
        mx.eval(mean)
    return tn, td, mean


def moe(mlp, x, cal, kept):
    inds, s, a, h = experts(mlp, x)
    if cal is None:
        y = down(mlp, h, inds)
    else:
        m1, m2 = mask_of(a, h, s, *cal[:2])
        kept.append((m1.mean(), m2.mean()))
        y = down(mlp, mx.where(m2, h, 0), inds)
        if cal[2] is not None:
            y = y + cal[2][inds]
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
    hc = model.model.embed_tokens(mx.array([tok.encode(p.read_text())[:512] for p in CAL]))
    mc = create_attention_mask(hc, None)
    kept = [[] for _ in VARIANTS]
    for i in range(len(model.model.layers)):
        layer = model.model.layers[i]
        hc = hc + layer.self_attn(layer.input_layernorm(hc), mc, None)
        xc = layer.post_attention_layernorm(hc)
        for v, variant in enumerate(VARIANTS):
            cal = calibrate(layer.mlp, xc, variant)
            a = hs[v] + layer.self_attn(layer.input_layernorm(hs[v]), mask, None)
            hs[v] = a + moe(layer.mlp, layer.post_attention_layernorm(a), cal, kept[v])
            mx.eval(hs[v], kept[v])
        hc = hc + layer.mlp(xc)
        mx.eval(hc)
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
    for v, r, ks in zip(VARIANTS, acc, kept):
        n, d = [sum(k[c].item() for k in ks) / len(ks) if ks else 1.0 for c in (0, 1)]
        saved = ((1 - n) * MB["up"] + (1 - d) * MB["down"] * 8 / 9) / sum(MB.values())
        r = {"variant": v, "up_read": round(n, 3), "down_read": round(d, 3), "layer_bytes_saved": round(saved, 3)} | {k: round(x / count, 4) for k, x in r.items()}
        out.append(r)
        print(r)
    json.dump({"tokens": count, "results": out}, open(argv[1], "w"), indent=1)
    print(f"{time.perf_counter() - t0:.0f} s, peak {mx.get_peak_memory() / 1e9:.2f} GB")


main()
