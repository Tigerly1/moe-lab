"""Round 26: is the two-kernel linear attention bit-identical to mlx-lm? Real weights, output and both states per token.

    cd <mlx-lm main checkout> && PYTHONPATH=. python <this file> <model part>
"""

import json
import sys
import types
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.qwen4_exp import config, layers

HERE = Path(__file__).parent
cfg = json.loads((Path(sys.argv[1]).parent / "config.json").read_text())["text_config"]
args = config.ModelArgs.from_dict({"model_type": "qwen4_exp", "text_config": cfg}).text_config
args = config.TextArgs.from_dict(args) if isinstance(args, dict) else args
WEIGHTS = mx.load(sys.argv[1])


def variant(*edits):
    s = (HERE / "r26_delta.py").read_text()
    for a, b in edits:
        assert a in s, a
        s = s.replace(a, b, 1)
    m = types.ModuleType("delta")
    exec(compile(s, "r26_delta.py", "exec"), m.__dict__)
    return m


def load(i):
    m, p = layers.GatedDeltaNet(args), f"model.layers.{i}.linear_attn."
    nn.quantize(m, group_size=64, bits=4, class_predicate=lambda q, l: hasattr(l, "to_quantized") and f"{p}{q}.scales" in WEIGHTS)
    m.load_weights([(k[len(p) :], v) for k, v in WEIGHTS.items() if k.startswith(p)])
    m.eval()
    return m


MUT = {
    "none (must be 0)": [],
    "q not rounded after the norm": [("T qn = inv_q * static_cast<T>(static_cast<float>(q_[e]) * qr);", "float qn = float(inv_q) * (static_cast<float>(q_[e]) * qr);")],
    "k not rounded in the update": [("T kn = inv_k * static_cast<T>(static_cast<float>(k_[e]) * kr);\n            T qn", "float kn = float(inv_k) * (static_cast<float>(k_[e]) * kr);\n            T qn")],
    "partial sums added in a line": [("((part[0] + part[1]) + (part[2] + part[3])) +\n        ((part[4] + part[5]) + (part[6] + part[7]));", "part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];")],
    "output not rounded before the norm": [("threadgroup T yt[128];", "threadgroup float yt[128];"), ("yt[dv] = static_cast<T>(out);", "yt[dv] = out;")],
    "softplus in float32": [("gdn_logaddexp<T>(ab, T(0))", "gdn_logaddexp<float>(float(a) + float(dt_bias[hv]), 0.0f)")],
    "convolution not rounded": [("T c = static_cast<T>(acc);", "float c = acc;"), ("p[o] = c * gdn_sigmoid<T>(c);", "p[o] = static_cast<T>(c * gdn_sigmoid<float>(c));")],
    "convolution taps in reverse": [("for (int j = 0; j < 4; j++) {\n            auto wj", "for (int j = 3; j >= 0; j--) {\n            auto wj")],
}
if __name__ == "__main__":
    nets = [(i, load(i)) for i in range(8, 18) if cfg["layer_types"][i] == "linear_attention"]
    print(f"{len(nets)} layers x 3 scales x 24 tokens; values that differ      output   conv state   recurrent state")
    for name, edits in MUT.items():
        fused, d = variant(*edits), [0, 0, 0]
        for i, net in nets:
            for scale in (0.01, 1.0, 30.0):
                x = (scale * mx.random.normal((1, 29, 2048), key=mx.random.key(i))).astype(mx.bfloat16)
                a = ArraysCache(2)
                net(x[:, :5], None, a)
                b = [a[0], a[1]]
                for t in range(5, 29):
                    y = net(x[:, t : t + 1], None, a)
                    z = net.out_proj(fused.gated_delta_token(net, x[:, t : t + 1], b))
                    for k, (p, q) in enumerate(((y, z), (a[0], b[0]), (a[1], b[1]))):
                        assert p.shape == q.shape and p.dtype == q.dtype and not mx.isnan(p).any().item(), (p.shape, q.shape, p.dtype, q.dtype)
                        d[k] += (p != q).sum().item()
                    if edits:
                        b = [a[0], a[1]]  # a mutant starts every token from the right state
        print(f"  {name:48s}{d[0]:9d}{d[1]:13d}{d[2]:18d}", flush=True)
