"""Round 21c: quality of fixed per-layer thresholds, calibrated on one set of texts and tested on others.

A variant is {"n": f, "o": f}: in every layer, neurons with score * |silu(gate)| (up and down skip them) and o_proj
inputs with |x| below a fixed threshold are not read; the threshold keeps the share f on the calibration texts.
Layer by layer, no full model load. Bytes are codes only (8/9 of a matrix).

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


class Cut(nn.Module):
    """o_proj that drops small inputs, or records |x| when thr is None."""

    def __init__(self, inner, thr, kept):
        super().__init__()
        self.inner, self._thr, self._kept = inner, thr, kept

    def __call__(self, x):
        a = mx.abs(x)
        if self._thr is None:
            self._kept.append(a)
            return self.inner(x)
        self._kept.append((a > self._thr).mean())
        return self.inner(mx.where(a > self._thr, x, 0))


def forward(layer, h, mask, tn, to, kn, ko):
    """One decoder layer. tn / to: thresholds (None: record the values into kn / ko; 'off': stock)."""
    att, mlp = layer.self_attn, layer.mlp
    x = layer.input_layernorm(h)
    if to == "off":
        r = att(x, mask, None)
    else:
        inner = att.o_proj
        att.o_proj = Cut(inner, to, ko)
        r = att(x, mask, None)
        att.o_proj = inner
    h = h + r
    x = layer.post_attention_layernorm(h)
    p = mx.softmax(mlp.gate(x), axis=-1, precise=True)
    k = mlp.top_k
    inds = mx.argpartition(p, kth=-k, axis=-1)[..., -k:]
    s = mx.take_along_axis(p, inds, -1)
    s = s / s.sum(-1, keepdims=True)
    glu = mlp.switch_mlp
    xe = x[..., None, None, :]
    g = nn.silu(glu.gate_proj(xe, inds))[..., 0, :]
    y = g * glu.up_proj(xe, inds)[..., 0, :]
    if tn != "off":
        a = s[..., None] * mx.abs(g).astype(mx.float32)
        if tn is None:
            kn.append(a)
        else:
            kn.append((a >= tn).mean())
            y = mx.where(a >= tn, y, 0)
    y = glu.down_proj(y[..., None, :], inds)[..., 0, :]
    return h + (y * s[..., None]).sum(-2).astype(x.dtype)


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
    hc = model.model.embed_tokens(mx.array([tok.encode(p.read_text())[:256] for p in CAL]))
    mc = create_attention_mask(hc, None)
    kept = [([], []) for _ in VARIANTS]
    for i in range(len(model.model.layers)):
        layer = model.model.layers[i]
        an, ao = [], []
        hc = forward(layer, hc, mc, None, None, an, ao)
        an, ao = mx.sort(an[0].flatten()), mx.sort(ao[0].flatten())
        mx.eval(hc, an, ao)
        for v, variant in enumerate(VARIANTS):
            tn, to = [a[int((1 - variant[m]) * a.size)] if m in variant else "off" for m, a in (("n", an), ("o", ao))]
            hs[v] = forward(layer, hs[v], mask, tn, to, *kept[v])
            mx.eval(hs[v], kept[v])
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
    for v, r, (kn, ko) in zip(VARIANTS, acc, kept):
        n, o = [sum(k.item() for k in ks) / len(ks) if ks else 1.0 for ks in (kn, ko)]
        saved = ((1 - n) * (MB["up"] + MB["down"]) + (1 - o) * MB["o"]) * 8 / 9 / sum(MB.values())
        r = {"variant": v, "kept_n": round(n, 3), "kept_o": round(o, 3), "layer_bytes_saved": round(saved, 3)} | {k: round(x / count, 4) for k, x in r.items()}
        out.append(r)
        print(r)
    json.dump({"tokens": count, "results": out}, open(argv[1], "w"), indent=1)
    print(f"{time.perf_counter() - t0:.0f} s, peak {mx.get_peak_memory() / 1e9:.2f} GB")


main()
