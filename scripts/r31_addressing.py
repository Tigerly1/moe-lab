"""Round 31: the same matrix-vector arithmetic with addresses computed from k each step or with pointers that move on,
as MLX writes it; for a plain 4-bit matmul, for the expert kernels, and with coded scales (r31_scale_code.py) that use a
table of reciprocals. All must give the bits of MLX. Arguments of r31_time.py."""

import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent))
import r31_qwen36 as k
from r31_scale_code import DECODE, PLAIN, qmv
from r31_time import load

REC = DECODE.replace("static_cast<T>(float(bias) / -float(q))", "static_cast<T>(float(bias) * REC[q])").replace(
    "template <typename T>\ninline T scale_of", "constant float REC[16] = {0, " + ", ".join(f"{-1 / q!r}f" for q in range(1, 16)) + "};\ntemplate <typename T>\ninline T scale_of")
assert "REC[q]" in REC and "constant float REC" in REC
CODES = k._kernel("r31_codes_rec", ["s", "b"], ["c"], """
    uint i = thread_position_in_grid.x;
    uint v = 0;
    for (uint j = 0; j < 8; j++) {
        T sc = s[i * 8 + j], bi = b[i * 8 + j];
        for (uint q = 1; q < 16; q++) {
            if (as_type<ushort>(scale_of<T>(bi, q)) == as_type<ushort>(sc)) { v |= q << (4 * j); break; }
        }
    }
    c[i] = v;
""", REC)
MOVE = """
    int row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    uint lane = thread_index_in_simdgroup;
    const device uint8_t* wp = (const device uint8_t*)w + row0 * (K / 2) + lane * 8;
    const device T* bp = b + row0 * (K / 64) + lane / 4;
    const device T* sp = s + row0 * (K / 64) + lane / 4;
    const device T* xp = x + lane * 16;
    float acc[4] = {0};
    float xs[16];
    CODEPTR
    for (int k = 0; k < K; k += 512) {
        float sum = load4<16>(xp, xs);
        for (int i = 0; i < 4; i++) {
            T bi = bp[i * (K / 64)];
            SCALE
            acc[i] += dot4<16>((const device uint16_t*)(wp + i * (K / 2)), xs, sc, bi, sum);
        }
        wp += 256; bp += 8; sp += 8; xp += 512;
        CODEMOVE
    }
    for (int i = 0; i < 4; i++) {
        float v = simd_sum(acc[i]);
        if (lane == 0) y[row0 + i] = static_cast<T>(v);
    }
"""
MOVED = k._kernel("r31_qmv_move", ["x", "w", "s", "b"], ["y"], MOVE.replace("SCALE", "T sc = sp[i * (K / 64)];").replace("CODEPTR", "").replace("CODEMOVE", ""), DECODE)
CODED = k._kernel("r31_qmv_move_coded", ["x", "w", "s", "b", "c"], ["y"], MOVE.replace("SCALE", """uint q = (cp[i * (K / 512)] >> (lane & 28)) & 15;
            T sc = q ? scale_of<T>(bi, q) : sp[i * (K / 64)];""").replace("CODEPTR", "const device uint* cp = c + row0 * (K / 512);").replace("CODEMOVE", "cp += 1;"), REC)

g_old = """    for (int k = lane * 16; k < D; k += 512) {
        float sum = load4<16>(x + k, xs);
        int g = k / 64;
        ga += dot4<16>(gq + k / 4, xs, gsc[g], gbi[g], sum);
        ua += dot4<16>(uq + k / 4, xs, usc[g], ubi[g], sum);
    }"""
g_new = """    const device T* xp = x + lane * 16;
    gq += lane * 4; uq += lane * 4; gsc += lane / 4; gbi += lane / 4; usc += lane / 4; ubi += lane / 4;
    for (int k = 0; k < D; k += 512) {
        float sum = load4<16>(xp, xs);
        ga += dot4<16>(gq, xs, gsc[0], gbi[0], sum);
        ua += dot4<16>(uq, xs, usc[0], ubi[0], sum);
        xp += 512; gq += 128; uq += 128; gsc += 8; gbi += 8; usc += 8; ubi += 8;
    }"""
assert k.GATE_UP_SRC.count(g_old) == 1
gu = ["x", "inds", "gw", "gs", "gb", "uw", "us", "ub", "hgw", "hgs", "hgb", "huw", "hus", "hub", "kw", "ks", "kb"]
GATE_UP_MOVE = k._kernel("r31_gate_up_move", gu, ["h", "sg"], k.GATE_UP_SRC.replace(g_old, g_new))


def codes(l):
    return CODES(inputs=[l.scales, l.biases], template=[("T", l.scales.dtype)], grid=(l.scales.size // 8, 1, 1), threadgroup=(256, 1, 1),
                 output_shapes=[(l.scales.size // 8,)], output_dtypes=[mx.uint32])[0]


def moe_with(kern, spt):
    def f(block, x):
        old, k.GATE_UP = k.GATE_UP, kern
        y = k.moe(block, x, spt)
        k.GATE_UP = old
        return y

    return f


def compare(name, arms, x, r, ref):
    bad = {a: 0 for a in arms}
    for s in range(12):
        z = (mx.random.normal(x.shape, key=mx.random.key(s)) * 10 ** (s % 5 - 2)).astype(mx.bfloat16)
        want = ref(z).view(mx.uint16)
        for a, f in arms.items():
            bad[a] += (f(z).view(mx.uint16) != want).sum().item()

    def chain(f):
        z = x
        for _ in range(r):
            z = x + f(z).reshape(-1)[:1] * 0
        s = time.perf_counter()
        mx.eval(z)
        return (time.perf_counter() - s) / r * 1e6

    ms = {a: [] for a in arms}
    for i in range(9):
        for a in list(arms)[:: 1 if i % 2 else -1]:
            ms[a].append(chain(arms[a]))
    print(f"{name:12s}" + "  ".join(f"{a} {statistics.median(v[1:]):.1f} us ({bad[a]} differ)" for a, v in ms.items()), flush=True)


def main():
    m, _ = load(Path(sys.argv[1]))
    n, mlp = m.layers[0].linear_attn, m.layers[0].mlp
    for name, l, r in (("lm_head", m.lm_head, 20), ("in_proj_qkv", n.in_proj_qkv, 80), ("out_proj", n.out_proj, 80)):
        c = codes(l)
        mx.eval(c)
        x = mx.random.normal((1, 1, l.scales.shape[1] * 64), key=mx.random.key(0)).astype(mx.bfloat16)
        compare(name, {"MLX": l, "index": lambda z: qmv(PLAIN, l, z), "moving pointer": lambda z: qmv(MOVED, l, z), "coded, table": lambda z: qmv(CODED, l, z, c)}, x, r, l)
        print(f"            groups that keep the stored scale: {sum(((c >> (4 * j)) & 15 == 0).sum().item() for j in range(8)) / l.scales.size:.3%}")
    x = mx.random.normal((1, 1, 2048), key=mx.random.key(0)).astype(mx.bfloat16)
    arms = {"stock": mlp} | {f"{n_} {s}": (lambda z, f=moe_with(kern, s): f(mlp, z)) for n_, kern in (("index", k.GATE_UP), ("moving", GATE_UP_MOVE)) for s in ((2, 4), (4, 4), (2, 2))}
    compare("experts", arms, x, 60, mlp)


if __name__ == "__main__":
    main()
