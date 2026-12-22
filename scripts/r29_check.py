"""Round 29: bits of the fused long-context attention against stock, on the real weights of one full-attention layer.

Inputs have three scales; the cache starts with a random prompt of a few thousand tokens. Compares the output of the
layer and both caches after every token. Then the picked blocks alone, with many equal scores, and broken variants
of the kernels, which must differ.

    cd <mlx-lm main checkout> && PYTHONPATH=. python <this file> pr2053.py pr2054.py model-00004-of-00007.safetensors
"""

import copy
import sys
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).parent))
import r29_attention as fast
from r25_qwen4 import build
from mlx_lm.models.cache import make_prompt_cache


def differ(a, b):
    return (a.view(mx.uint16) != b.view(mx.uint16)).sum().item() if a.dtype == mx.bfloat16 else (a != b).sum().item()


def picks():
    """Picked blocks that differ from argpartition over 300 score sets; small integers give many equal scores."""
    wrong = 0
    for t in range(300):
        n = [512, 513, 700, 1024, 1500, 2048, 2049, 3000, 4096][t % 9]
        s = mx.random.randint(-3, [2, 4, 40][t % 3], (1, 4, 1, n), key=mx.random.key(t)).astype(mx.float32)
        if t % 2:
            s = mx.random.normal((1, 4, 1, n), key=mx.random.key(t)) * 3
        ref = mx.maximum(s, 0).sum(axis=1) / 128**0.5
        wrong += (mx.argpartition(-ref, 511, axis=-1)[0, 0, :512] != fast.pick_blocks(s, 512)).sum().item()
    return wrong


def main():
    m = build(sys.argv[3])
    i, layer = next((i, l) for i, l in enumerate(m.layers) if l.layer_type != "linear_attention")
    att, key = layer.self_attn, mx.random.key(0)

    def tokens(prompt, scale, steps, run):
        cache = make_prompt_cache(m)[i]
        x = (mx.random.normal((1, prompt + steps, 2048), key=mx.random.key(prompt)) * scale).astype(mx.bfloat16)
        for j in range(0, prompt, 512):
            mx.eval(att(x[:, j : min(j + 512, prompt)], None if j else "causal", cache))
        out = [run(x[:, j : j + 1], cache) for j in range(prompt, prompt + steps)]
        mx.eval(out)
        return mx.concatenate(out, 1), [a for _, a in tree_flatten(cache.state) if isinstance(a, mx.array)]

    stock = lambda x, c: att(x, None, c)
    fused = lambda x, c: fast.attention_token(att, x, c)
    total = 0
    for prompt in (5, 700, 2040, 4001, 8190, 12000):
        for scale in (0.1, 1.0, 8.0):
            (a, ca), (b, cb) = (tokens(prompt, scale, 16, f) for f in (stock, fused))
            d, dc = differ(a, b), sum(differ(p, q) for p, q in zip(ca, cb))
            total += d + dc
            print(f"cache {prompt:6d} scale {scale:4.1f}: {d} of {a.size} output values differ, {dc} in the caches", flush=True)

    wrong = picks()
    print(f"picked blocks: {wrong} of {300 * 512} differ over 300 score sets, half of them with ties")
    total += wrong

    print("broken variants (must differ):")
    src = {"prep": fast._PREP, "pick": fast._PICK, "read": fast._READ, "join": fast._JOIN}
    names = {"prep": (["qg", "k", "qk", "raw", "wq", "wk", "wiq", "wik", "offset", "eps", "scale", "log_base"], ["q", "key", "iq", "block"]),
             "pick": (["s", "root"], ["ids"]), "read": (["q", "keys", "values", "ids", "kv_len", "scale"], ["parts", "sums", "maxs"]),
             "join": (["parts", "sums", "maxs", "gate"], ["out"])}
    ref = tokens(4001, 1.0, 16, stock)[0]
    for k, what, old, new in [
        ("prep", "norm not rounded before the weight", "T y = w[e] * static_cast<T>(static_cast<float>(vals[e]) * inv);", "T y = static_cast<T>(float(w[e]) * (static_cast<float>(vals[e]) * inv));"),
        ("prep", "block key at the position of the token", "v == 22 ? offset - 3 : offset", "offset"),
        ("prep", "mean of the block not rounded", "float f = xi;", "float f = v == 22 ? (float(old[e]) + float(old[128 + e]) + float(old[256 + e]) + float(x[e])) * 0.25f : float(xi);"),
        ("pick", "equal scores in another order", "order[j] = j;", "order[j] = j; score[j] = score[j] * (1 + 1e-7f * (j % 3));"),
        ("pick", "blocks in a mixed order", "ids[j] = order[j];", "ids[(j * 7) % K] = order[j];"),
        ("pick", "no relu", "metal::max(s[h * n + j], 0.0f)", "s[h * n + j]"),
        ("read", "own block left out", "(K + 1) * 4", "K * 4"),
        ("read", "partial sums a little larger", "static_cast<T>(o[h][j]);", "static_cast<T>(o[h][j] * 1.004f);"),
        ("read", "keys walked backwards", "int b = i / 4;", "int b = K - i / 4;"),
        ("join", "gate in fp32", "static_cast<T>(o[i]) * att_sigmoid<T>(gate[at])", "static_cast<T>(o[i] * att_sigmoid<float>(float(gate[at])))"),
        ("join", "output not rounded before the gate", "static_cast<T>(o[i]) * att_sigmoid<T>(gate[at])", "static_cast<T>(o[i] * float(att_sigmoid<T>(gate[at])))"),
    ]:
        assert old in src[k]
        good = getattr(fast, k)
        setattr(fast, k, mx.fast.metal_kernel(name=f"mut_{abs(hash(what))}", input_names=names[k][0], output_names=names[k][1],
                                              header=fast._SORT if k == "pick" else fast._HEADER, source=src[k].replace(old, new)))
        d, p = differ(ref, tokens(4001, 1.0, 16, fused)[0]), picks() if k == "pick" else 0
        setattr(fast, k, good)
        print(f"  {k}: {what:38s}{d:7d} of {ref.size} outputs, {p} picks differ{'' if d or p else '  <-- NOT CAUGHT'}", flush=True)
    print("ALL EQUAL" if total == 0 else f"{total} DIFFERENCES")


main()
