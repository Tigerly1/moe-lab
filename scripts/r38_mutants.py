"""Round 38: do the tests of the gated_delta_net_step change notice a broken kernel or a missing gate condition?

Run in the mlx-lm checkout with the change: python r38_mutants.py out.json. Each mutant changes one piece of text in memory only.
A mutant that does not compile proves nothing, so it is reported as invalid."""
import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.getcwd())
import mlx_lm.models.qwen3_5.kernels as K
import mlx_lm.models.qwen3_5.layers as L
import tests.test_gated_delta as T

KERNEL, LAYER = open(K.__file__).read(), open(L.__file__).read()
CALL = L.GatedDeltaNet.__call__
G = "layer"
MUTANTS = [
    ("hk = hv", "uint hk = hv / (HV / HK);", "uint hk = hv % HK;"),
    ("taps reversed", "conv_weight[c * 4 + i]", "conv_weight[c * 4 + 3 - i]"),
    ("conv state not shifted", "next[0] = taps[1];", "next[0] = taps[0];"),
    ("conv state row 2", "next[2 * C] = taps[3];", "next[2 * C] = taps[2];"),
    ("conv state written by a late head", "hv % (HV / HK) == 0", "hv % (HV / HK) == 1"),
    ("no cast after conv", "T x = static_cast<T>(acc);\n        qkv_head[tid] = x * net_sigmoid(x);", "qkv_head[tid] = static_cast<T>(acc * net_sigmoid(acc));"),
    ("softplus in fp32", "net_softplus<T>(a[head] + dt_bias[hv])", "net_softplus<float>(float(a[head]) + float(dt_bias[hv]))"),
    ("dt_bias of head 0", "dt_bias[hv]", "dt_bias[0]"),
    ("A_log of head 0", "A_log[hv]", "A_log[0]"),
    ("beta in fp32", "net_sigmoid<T>(b[head])", "net_sigmoid<float>(b[head])"),
    ("fast exp for decay", "float decay = metal::precise::exp", "float decay = metal::fast::exp"),
    ("order of the row sum", "((p[0] + p[1]) + (p[2] + p[3]))", "(((p[0] + p[1]) + p[2]) + p[3])"),
    ("shuffles in the other order", "v += simd_shuffle_xor(v, 1);\n    v += simd_shuffle_xor(v, 2);", "v += simd_shuffle_xor(v, 2);\n    v += simd_shuffle_xor(v, 1);"),
    ("q norm for k", "float k_inv = net_inv_rms(k,", "float k_inv = net_inv_rms(q,"),
    ("eps swapped", "net_inv_rms(out, norm_eps, lane)", "net_inv_rms(out, qk_eps, lane)"),
    ("scales swapped", "k_inv, k_scale)", "k_inv, q_scale)"),
    ("eps of q and k", "1e-6f / 128;", "1e-6f;"),
    ("row output not rounded", [("threadgroup T out[128];", "threadgroup float out[128];"), ("static_cast<T>(row_out)", "row_out"),
                                ("net_scale<T>(out[i], out_inv, norm_weight[i])", "norm_weight[i] * static_cast<T>(out[i] * out_inv)")], None),
    ("z of batch 0", "z[head * 128 + i]", "z[hv * 128 + i]"),
    ("qkv of batch 0", "qkv[size_t(batch) * C + c]", "qkv[c]"),
    ("old state in the output", "s[i] = s[i] + ki * delta;\n            acc += s[i] * qi;", "acc += s[i] * qi;\n            s[i] = s[i] + ki * delta;"),
    ("gate: dtypes", "or any(x.dtype != T for x in same_dtype)", ""),
    ("gate: conv width", "or conv_weight.shape != (C, 4, 1)", ""),
    ("gate: head size", "or state.shape != (B, HV, 128, 128)", ""),
    ("gate: switch", "not gated_delta._ENABLE_GDN_PACKED\n        or ", ""),
    ("gate: mask", "            and mask is None\n", "", G),
    ("gate: training", "            and not self.training\n", "", G),
    ("gate: lengths", "            and cache.lengths is None\n", "", G),
    ("gate: S", "S == 1\n            and", "True\n            and", G),
    ("gate: sharding", "            and self.sharding_group is None\n", "", G),
    ("no advance", "                cache.advance(1)\n", "", G),
]


def run():
    suite = unittest.defaultTestLoader.loadTestsFromNames([f"TestGatedDelta.{n}" for n in dir(T.TestGatedDelta) if n.startswith("test_net_step")], T)
    r = unittest.TextTestRunner(stream=io.StringIO(), failfast=True).run(suite)
    return r.wasSuccessful(), "".join(t for _, t in r.failures + r.errors)


def use(kernel, layer):
    ns = {"__name__": "mutant", "__file__": K.__file__}
    exec(compile(kernel, "kernel", "exec"), ns)
    T.gated_delta_net_step = L.gated_delta_net_step = ns["gated_delta_net_step"]
    if layer == LAYER:
        L.GatedDeltaNet.__call__ = CALL
    else:
        ns = {"__name__": "mutant"}
        exec(compile(layer, "layer", "exec"), ns)
        f = ns["GatedDeltaNet"].__call__
        L.GatedDeltaNet.__call__ = type(f)(f.__code__, L.__dict__, f.__name__, f.__defaults__, f.__closure__)


out = {}
use(KERNEL, LAYER)
assert run()[0], "the unbroken change must pass"
for name, old, new, *where in MUTANTS:
    kernel, layer = KERNEL, LAYER
    if where:
        assert layer.count(old) == 1, name
        layer = layer.replace(old, new)
    else:
        for a, b in old if isinstance(old, list) else [(old, new)]:
            assert a in kernel, name
            kernel = kernel.replace(a, b)
    use(kernel, layer)
    ok, text = run()
    out[name] = "MISSED" if ok else "invalid: does not compile" if not name.startswith("gate") and ("Unable to build" in text or "program_source" in text) else "caught"
    print(f"{out[name]:10s} {name}   {'' if ok else text.strip().splitlines()[-1][:90]}", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
