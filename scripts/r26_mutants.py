"""Round 26: can the bit-identity checks fail? Every mutant changes one rounding or one order of additions.

The sum over the experts is also compared in float32, before the rounding to bf16 that can hide a wrong order.
    cd <mlx-lm main checkout> && PYTHONPATH=. python <this file> <model part>
"""

import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen4_exp import layers

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
args = NS(num_experts_per_tok=8, hidden_size=2048, num_experts=256, moe_intermediate_size=512, shared_expert_intermediate_size=512,
          hc_count=4, hc_lowrank=256, rms_norm_eps=1e-6)
WEIGHTS = mx.load(sys.argv[1])


def variant(file, *edits):
    s = (HERE / file).read_text()
    for a, b in edits:
        assert s.count(a) == 1, (s.count(a), a)
        s = s.replace(a, b)
    m = types.ModuleType(file)
    exec(compile(s, file, "exec"), m.__dict__)
    return m


def load(m, prefix):
    nn.quantize(m, group_size=64, bits=4, class_predicate=lambda p, l: hasattr(l, "to_quantized") and p != "gate")
    m.load_weights([(k[len(prefix) :], v) for k, v in WEIGHTS.items() if k.startswith(prefix)])
    m.eval()
    return m


def diff(a, b):
    assert a.dtype == b.dtype and a.size == b.size, (a.dtype, b.dtype)
    return (a.flatten() != b.flatten()).sum().item()


def noise(seed, scale, *shape):
    return (scale * mx.random.normal(shape, key=mx.random.key(seed))).astype(mx.bfloat16)


RAW = ("y[row] = static_cast<T>(total) + s;", "y[row] = total;"), ("output_shapes=[x.shape], output_dtypes=[t],", "output_shapes=[x.shape], output_dtypes=[mx.float32],")
MOE = {
    "none (must be 0)": [],
    "experts added in reverse": [("for (int slot = 0; slot < K; slot++) {", "for (int slot = K - 1; slot >= 0; slot--) {")],
    "expert output not rounded": [("p[slot] = static_cast<T>(simd_sum(acc));", "p[slot] = simd_sum(acc);")],
    "fused multiply-add in the sum": [("total = total + q;", "total = fma(weights[slot], p[slot], total);")],
    "gate and up not rounded": [("T g = static_cast<T>(ga), u = static_cast<T>(ua);", "float g = ga, u = ua;"), ("T a = g * sigm(g);", "float a = g * sigm(g);"), ("h[slot * N + row] = a * u;", "h[slot * N + row] = static_cast<T>(a * u);")],
    "silu not rounded": [("T a = g * sigm(g);", "float a = float(g) * float(sigm(g));"), ("h[slot * N + row] = a * u;", "h[slot * N + row] = static_cast<T>(a * u);")],
    "precise exp in the softmax": [('"metal::fast::exp"', '"metal::precise::exp"')],
}
HYPER = {
    "none (must be 0)": [],
    "streams added in reverse": [("for (int s = 0; s < HC; s++) {", "for (int s = HC - 1; s >= 0; s--) {")],
    "norm not rounded before the scale": [("T n = static_cast<T>(v[i] * inv[0]);", "float n = v[i] * inv[0];"), ("normed[s * D + i0 + i] = n * w[s * D + i0 + i];", "normed[s * D + i0 + i] = static_cast<T>(n * w[s * D + i0 + i]);")],
    "x * inject not rounded": [("T p = x[i0 + i] * inj[s];", "float p = float(x[i0 + i]) * float(inj[s]);"), ("T n = hs[i] + p;", "T n = static_cast<T>(hs[i] + p);")],
    "down blocks added in reverse": [("for (int k = lane * 16; k < K; k += 512) {", "for (int k = K - 512 + lane * 16; k >= 0; k -= 512) {")],
    "down not rounded": [("T d = static_cast<T>(a) / static_cast<T>(HC);", "float d = a / HC;"), ("T y = sigm(d);", "float y = sigm(d);"), ("w[row] = d * y;", "w[row] = static_cast<T>(d * y);"), ("= static_cast<T>(2) * y;", "= static_cast<T>(2 * y);")],
    "up not rounded": [("T m = sigm(static_cast<T>(a));", "T m = static_cast<T>(sigm(a));")],
}
moes = [load(layers.SparseMoeBlock(args), f"model.layers.{i}.mlp.") for i in range(8, 18)]
ress = [load(layers.GatedResidual(args), f"model.layers.{i}.{p}_hyper_connection.") for i in range(8, 18) for p in ("attn", "mlp")]

print("MoE block: values that differ          float32 sum   weights   output")
for name, edits in MOE.items():
    out, raw, d = variant("r26_moe.py", *edits), variant("r26_moe.py", *edits, *RAW), [0, 0, 0]
    for i, moe in enumerate(moes):
        for j, scale in enumerate((0.05, 0.3, 1.0, 5.0)):
            x = noise(100 * i + j, scale, 1, 1, 2048)
            logits = moe.gate(x.astype(mx.float32))
            idx = mx.argpartition(-logits, 7, axis=-1)[..., :8]
            w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
            d[0] += diff((moe.switch_mlp(x, idx) * w[..., None]).sum(-2), raw.experts(moe, x, idx.flatten(), w.flatten()))
            d[1] += diff(w, out.route(logits, 8)[1])
            d[2] += diff(moe(x), out.block(moe, x))
    print(f"  {name:36s}{d[0]:11d}{d[1]:10d}{d[2]:9d}   of {len(moes) * 4 * 2048} (weights: {len(moes) * 4 * 8})", flush=True)

print("hyper-connections: values that differ        h   block input   next inject")
for name, edits in HYPER.items():
    fused, d = variant("r26_hyper.py", *edits), [0, 0, 0]
    for i, res in enumerate(ress):
        for j, scale in enumerate((0.1, 1.0, 30.0)):
            h, x = noise(100 * i + j, scale, 1, 1, 8192), noise(5000 + 100 * i + j, scale, 1, 1, 2048)
            inj = (2 * mx.random.uniform(shape=(1, 1, 4), key=mx.random.key(i))).astype(mx.bfloat16)
            h1 = layers._inject(h, x, inj)
            for k, (a, b) in enumerate(zip((h1, *res(h1)), fused.residual(res, h, x, inj))):
                d[k] += diff(a, b)
    print(f"  {name:36s}{d[0]:8d}{d[1]:14d}{d[2]:14d}", flush=True)
