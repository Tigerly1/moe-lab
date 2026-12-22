"""Round 21b: quality cost of skipping weak inputs (as TEAL, arXiv 2408.14690) and weak neurons, per matrix.

A variant is a dict of kept shares, 1 when absent:
  gate, up   share of the 2048 inputs (largest |x|) that gate_proj / up_proj of the experts read
  n          share of the 8 * 768 neurons (largest score * |silu(gate)|) that up_proj and down_proj read
  qkv, o     share of the inputs that q/k/v_proj and o_proj read
  noise      relative Gaussian noise on the expert input (the rounding floor of the agreement numbers)
Layer by layer, no full model load. Bytes are codes only (8/9 of a matrix).

    cd <mlx-lm checkout> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> out.json '[{"gate": 0.5}, ...]'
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
VARIANTS = [{}] + json.loads(argv[2])
MB = {"gate": 7.08, "up": 7.08, "down": 7.08, "qkv": 5.9, "o": 4.72}  # weight MB read per layer and token


def largest(x, f):
    """x with all but the round(f * n) largest |x| of the last axis set to 0."""
    if f >= 1:
        return x
    a = mx.abs(x)
    n = x.shape[-1]
    return mx.where(a >= mx.sort(a, -1)[..., n - round(f * n)][..., None], x, 0)


class Cut(nn.Module):
    def __init__(self, inner, f):
        super().__init__()
        self.inner, self._f = inner, f

    def __call__(self, x):
        return self.inner(largest(x, self._f))


def attention(att, x, mask, v):
    saved = {n: att[n] for n in ("q_proj", "k_proj", "v_proj", "o_proj")}
    for n, m in saved.items():
        att[n] = Cut(m, v.get("o" if n == "o_proj" else "qkv", 1))
    y = att(x, mask, None)
    for n, m in saved.items():
        att[n] = m
    return y


def moe(mlp, x, v):
    if "noise" in v:
        x = x * (1 + v["noise"] * mx.random.normal(x.shape)).astype(x.dtype)
    p = mx.softmax(mlp.gate(x), axis=-1, precise=True)
    k = mlp.top_k
    inds = mx.argpartition(p, kth=-k, axis=-1)[..., -k:]
    s = mx.take_along_axis(p, inds, -1)
    s = s / s.sum(-1, keepdims=True)
    glu = mlp.switch_mlp
    g = nn.silu(glu.gate_proj(largest(x, v.get("gate", 1))[..., None, None, :], inds))[..., 0, :]
    u = glu.up_proj(largest(x, v.get("up", 1))[..., None, None, :], inds)[..., 0, :]
    h = g * u
    if "n" in v:
        a = (s[..., None] * mx.abs(g).astype(mx.float32)).flatten(-2)
        thr = mx.sort(a, -1)[..., a.shape[-1] - round(v["n"] * a.shape[-1])]
        h = mx.where((a >= thr[..., None]).reshape(h.shape), h, 0)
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
    for i in range(len(model.model.layers)):
        layer = model.model.layers[i]
        for v, variant in enumerate(VARIANTS):
            a = hs[v] + attention(layer.self_attn, layer.input_layernorm(hs[v]), mask, variant)
            hs[v] = a + moe(layer.mlp, layer.post_attention_layernorm(a), variant)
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
    for v, r in zip(VARIANTS, acc):
        n = v.get("n", 1)
        read = {"gate": v.get("gate", 1), "up": min(v.get("up", 1), n), "down": n, "qkv": v.get("qkv", 1), "o": v.get("o", 1)}
        saved = sum((1 - read[m]) * MB[m] for m in MB) * 8 / 9 / sum(MB.values())
        r = {"variant": v, "layer_bytes_saved": round(saved, 3)} | {k: round(x / count, 4) for k, x in r.items()}
        out.append(r)
        print(r)
    json.dump({"tokens": count, "results": out}, open(argv[1], "w"), indent=1)
    print(f"{time.perf_counter() - t0:.0f} s, peak {mx.get_peak_memory() / 1e9:.2f} GB")


main()
