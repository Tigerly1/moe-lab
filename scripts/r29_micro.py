"""Round 29: microseconds of the parts of the long-context attention, each in a chain with a real data link.

Every link is one `add` of a value that depends on the output; the cost of a chain with that add alone is subtracted
in the same round. Random data, one full-attention layer's sizes.

    python r29_micro.py
"""

import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent))
import r29_attention as att

CHAIN, ROUNDS = 200, 9
T = mx.bfloat16


def chain(f, x):
    for _ in range(CHAIN):
        x = x + f(x).reshape(-1)[:1].astype(x.dtype) * 0
    t = time.perf_counter()
    mx.eval(x)
    return (time.perf_counter() - t) / CHAIN * 1e6


def main():
    r = lambda *s, t=T: mx.random.normal(s).astype(t)
    for n in (2300, 4033, 8000, 12000):
        nb = n // 4
        q, keys, values, gate = r(1, 16, 1, 256), r(1, 2, 12288, 256), r(1, 2, 12288, 256), r(1, 1, 4096)
        blocks, iq = r(1, 1, nb, 128, t=mx.float32), r(1, 4, 1, 128, t=mx.float32)
        s = r(1, 4, 1, nb, t=mx.float32)
        ids = mx.random.permutation(nb)[:512].astype(mx.uint32)
        parts = [r(16, 128, 256), mx.abs(r(16, 128, t=mx.float32)), r(16, 128, t=mx.float32)]
        tok = mx.concatenate([(ids[:, None] * 4 + mx.arange(4)).reshape(-1), mx.arange(4) + nb * 4])[None, None].astype(mx.int32)
        valid = tok < n
        mx.eval(q, keys, values, gate, blocks, iq, s, ids, parts, tok, valid)

        def read(share):
            return lambda x: att.read(
                inputs=[x, keys, values, ids, mx.array(n, mx.int32), mx.array(0.0625)],
                template=[("T", T), ("BLOCKS", 128), ("K", 512), ("SHARE", share)], grid=(64, 8 // share, 128), threadgroup=(32, 8 // share, 1),
                output_shapes=[(16, 128, 256), (16, 128), (16, 128)], output_dtypes=[T, mx.float32, mx.float32])[0]

        def rank(x):
            return mx.argpartition(-(mx.maximum(x, 0).sum(axis=1) / 128**0.5), 511, axis=-1)

        def gather(x):
            rows = mx.arange(0, 2 * 12288, 12288).reshape(1, -1, 1) + tok
            k, v = (mx.take(a.reshape(-1, 256), rows, axis=0) for a in (keys, values))
            return mx.fast.scaled_dot_product_attention(x, k, v, scale=0.0625, mask=valid[:, None])

        tests = {
            "score matmul": (lambda x: x @ blocks.swapaxes(-1, -2), iq),
            "argpartition alone": (lambda x: mx.argpartition(x[:, :1], 511, axis=-1), s),
            "stock pick": (rank, s), "pick": (lambda x: att.pick_blocks(x, 512), s),
            "stock gather + attention": (gather, q),
            **{f"read, {h} heads share": (read(h), q) for h in (1, 2, 4, 8)},
            "join": (lambda x: att.join(inputs=[x, *parts[1:], gate], template=[("T", T), ("BLOCKS", 128)], grid=(1024 * 16, 1, 1), threadgroup=(1024, 1, 1), output_shapes=[(1, 1, 4096)], output_dtypes=[T])[0], parts[0]),
        }
        us = {k: [] for k in tests}
        for i in range(ROUNDS + 1):
            for k, (f, x) in tests.items():
                d = chain(f, x) - chain(lambda y: y, x)
                if i:
                    us[k].append(d)
        print(f"{n:6d} tokens  " + "  ".join(f"{k} {statistics.median(v):.1f}" for k, v in us.items()), flush=True)


main()
