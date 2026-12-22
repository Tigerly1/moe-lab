"""Round 29: bits of the n-gram kernels against stock, with broken variants that must be caught. Random small tables,
200 cases, also with end-of-text tokens in the history. Arguments of r25_qwen4.py; run in the mlx-lm main checkout."""

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent))
import r29_ngram as fast
from r26_full_check import stand_in

CASES = 200


class Cache(list):
    lengths = None


def differ(a, b):
    return (a.view(mx.uint16) != b.view(mx.uint16)).sum().item() if a.dtype == mx.bfloat16 else (a != b).sum().item()


def run(ple):
    """Values that differ: lookup, convolution, states, whole layer."""
    e, out = ple.ple_embedding, [0, 0, 0, 0]
    for t in range(CASES):
        key, scale = mx.random.split(mx.random.key(t), 5), [0.1, 1.0, 8.0][t % 3]
        prev, ids = mx.random.randint(0, 248000, (1, 2), key=key[0]), mx.random.randint(0, 248000, (1, 1), key=key[1])
        if t % 3 == 0:
            prev[0, 1] = e.eos_token_id
        if t % 5 == 0:
            prev[0, 0] = e.eos_token_id
        prev = prev ^ e.eos_token_id
        x, state, h = ((mx.random.normal((1, n, 8192), key=k) * scale).astype(mx.bfloat16) for n, k in ((1, key[2]), (9, key[3]), (1, key[4])))
        # Sizes from 2^-9 to 2^9, or the order of the additions would not matter: products of bf16 are exact in fp32.
        x, state = (v * 2.0 ** mx.random.randint(-9, 10, v.shape, key=key[4]) for v in (x, state))
        x, state = x.astype(mx.bfloat16), state.astype(mx.bfloat16)
        a, b = Cache([None, None, state, prev]), Cache([None, None, state, prev])
        out[0] += differ(e(ids, a), fast.embedding(e, ids, b))
        out[1] += differ(ple._short_conv(x, a), fast.short_conv(ple, x, b))
        out[2] += differ(a[2], b[2]) + differ(a[3], b[3])
        a, b = Cache([None, None, state, prev]), Cache([None, None, state, prev])
        out[3] += differ(ple(h, ids, a), fast.ngram_token(ple, h, ids, b)) + differ(a[2], b[2]) + differ(a[3], b[3])
    return out


def main():
    ple = stand_in(sys.argv[3]).layers[1].ple
    assert fast.supported(ple)
    ref = run(ple)
    print(f"values that differ in {CASES} cases: lookup {ref[0]}, convolution {ref[1]}, states {ref[2]}, whole layer {ref[3]}")
    print("broken variants (must differ):")
    names = {"lookup": (["ids", "prev", "hash"] + [f"{a}{h}" for h in range(8) for a in "wsb"], fast._LOOKUP), "conv": (["x", "state", "w"], fast._CONV)}
    for k, what, old, new in [
        ("lookup", "older token kept after end of text", "t1 == eos ? eos : (int64_t(prev[0]) ^ eos)", "int64_t(prev[0]) ^ eos"),
        ("lookup", "scale of the wrong group", "s[row * 2 + e / 64]", "s[row * 2]"),
        ("conv", "taps added newest first", "acc += static_cast<float>(x[c]) * static_cast<float>(w[c * 4 + 3]);", "acc = acc + 0; acc = static_cast<float>(x[c]) * static_cast<float>(w[c * 4 + 3]) + static_cast<float>(state[2 * DIL * C + c]) * static_cast<float>(w[c * 4 + 2]) + static_cast<float>(state[DIL * C + c]) * static_cast<float>(w[c * 4 + 1]) + static_cast<float>(state[c]) * static_cast<float>(w[c * 4]);"),
        ("conv", "no rounding before silu", "out[c] = y * sig;", "out[c] = static_cast<T>(acc * float(sig));"),
        ("conv", "silu with a fast exp", "metal::precise::exp", "metal::fast::exp"),
    ]:
        inputs, src = names[k]
        assert old in src
        good = getattr(fast, k)
        setattr(fast, k, mx.fast.metal_kernel(name=f"mut_{abs(hash(what))}", input_names=inputs, output_names=["out"], source=src.replace(old, new)))
        d = run(ple)
        setattr(fast, k, good)
        print(f"  {k}: {what:38s} lookup {d[0]}, convolution {d[1]}, whole layer {d[3]}{'' if any(d) else '  <-- NOT CAUGHT'}", flush=True)


main()
