"""Round 29: the two slow parts of the n-gram layer of Qwen4 for one token, with the bits of stock.

  lookup  the hash of the last three tokens and the rows of 8 tables, dequantized; two dispatches give all 16 heads.
          Stock: 8 int64 operations in a row, then 3 gathers, a dequantize and a copy for each head.
  conv    the depthwise convolution and silu. MLX has no short path for a depthwise conv1d with dilation, so stock
          takes the general grouped convolution: about 217 us for 8,192 channels of 4 taps.
The rest of the layer stays stock.
"""

import math

import mlx.core as mx
import mlx.nn as nn

_LOOKUP = """
    int head = threadgroup_position_in_grid.x;
    int e = thread_position_in_threadgroup.x;
    // history: slots hold token ^ eos; the older token reads as eos after an eos.
    int64_t eos = hash[0];
    int64_t t0 = ids[0];
    int64_t t1 = int64_t(prev[1]) ^ eos;
    int64_t t2 = t1 == eos ? eos : (int64_t(prev[0]) ^ eos);
    int64_t mixed = (t0 * hash[1]) ^ (t1 * hash[2]);
    if (TRIGRAM) {
        mixed ^= t2 * hash[3];
    }
    size_t row = mixed % hash[4 + head];
    const device uint32_t* w;
    const device T* s;
    const device T* b;
    switch (head) {
TABLES
    }
    uint q = (w[row * 16 + e / 8] >> (4 * (e % 8))) & 0xf;
    out[head * 128 + e] = s[row * 2 + e / 64] * static_cast<T>(q) + b[row * 2 + e / 64];
""".replace("TABLES", "\n".join(f"        case {h}: w = w{h}; s = s{h}; b = b{h}; break;" for h in range(8)))

_CONV = """
    uint c = thread_position_in_grid.x;
    float acc = 0;
    for (int j = 0; j < 3; j++) {
        acc += static_cast<float>(state[j * DIL * C + c]) * static_cast<float>(w[c * 4 + j]);
    }
    acc += static_cast<float>(x[c]) * static_cast<float>(w[c * 4 + 3]);
    T y = static_cast<T>(acc);
    auto g = 1 / (1 + metal::precise::exp(metal::abs(y)));
    T sig = (y < 0) ? g : 1 - g;
    out[c] = y * sig;
"""

lookup = mx.fast.metal_kernel(name="ngram_lookup", source=_LOOKUP, output_names=["out"],
                              input_names=["ids", "prev", "hash"] + [f"{a}{h}" for h in range(8) for a in "wsb"])
conv = mx.fast.metal_kernel(name="ngram_conv", source=_CONV, input_names=["x", "state", "w"], output_names=["out"])


def supported(ple):
    e = ple.ple_embedding
    return (e.ngram_size, e.heads_per_ngram) == (3, 8) and ple.conv1d.weight.shape[1:] == (4, 1) and all(
        isinstance(t, nn.QuantizedEmbedding) and (t.bits, t.group_size, t.mode, t.weight.shape[1]) == (4, 64, "affine", 16)
        for t in e.ngram_embedding)


_consts = {}


def _const(e, g):
    if (id(e), g) not in _consts:
        _consts[id(e), g] = mx.array([e.eos_token_id, *e._mults.tolist(), *e.head_vocab_sizes[g * 8 : g * 8 + 8]], mx.int64)
    return _consts[id(e), g]


def embedding(e, ids, cache):
    """NGramEmbedding.__call__ for one token with state."""
    prev, halves = cache[3], []
    for g in range(2):
        tables = [a for t in e.ngram_embedding[g * 8 : g * 8 + 8] for a in (t.weight, t.scales, t.biases)]
        T = tables[1].dtype
        halves += lookup(inputs=[ids, prev, _const(e, g), *tables], template=[("T", T), ("TRIGRAM", g == 1)],
                         grid=(128 * 8, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(1, 1, 1024)], output_dtypes=[T])
    cache[3] = mx.concatenate([prev[:, 1:], ids ^ e.eos_token_id], axis=1)
    return mx.concatenate(halves, axis=-1)


def short_conv(ple, x, cache):
    state = cache[2]
    cache[2] = mx.contiguous(mx.concatenate([state[:, 1:], x], axis=1))
    return conv(inputs=[x, state, ple.conv1d.weight], template=[("T", x.dtype), ("C", x.shape[-1]), ("DIL", state.shape[1] // 3)],
                grid=(x.shape[-1], 1, 1), threadgroup=(256, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype])[0]


def ngram_token(ple, hidden, ids, cache):
    """PLELayer.__call__ for one token; stock without state or in another format."""
    if ids.shape != (1, 1) or cache[2] is None or cache[3] is None or not supported(ple):
        return ple(hidden, ids, cache)
    emb = embedding(ple.ple_embedding, ids, cache)
    key = ple.norm_key(ple.key_proj(emb)).reshape(1, 1, ple.hc, ple.d)
    query = ple.norm_query(hidden).reshape(1, 1, ple.hc, ple.d)
    gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(ple.d)
    gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    gated = (mx.sigmoid(gate) * ple.value_proj(emb)[..., None, :]).reshape(1, 1, -1)
    return gated + short_conv(ple, ple.norm_conv(gated), cache)
