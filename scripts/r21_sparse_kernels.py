"""Round 21: single-token expert kernels that do not read weakly gated neurons (affine 4-bit, group 64).

Two stages, like mlx-lm#2053 (whose header with the 4-bit dot product is reused):
  gate_up   a simdgroup reads one gate row, computes a = score * silu(g), and reads the up row only if |a| >= thr
  down      y = sum_j h_j * down[:, j]. The stock layout stores down by output row, so a skipped neuron saves
            nothing there. down_t uses the same 4-bit codes stored by neuron (lossless transpose; scales and biases
            transposed too), so a neuron with h_j = 0 is not read.
With thr = 0 both compute the same sum as #2053.
"""

import mlx.core as mx
from mlx_lm.kernels.switch_glu import _DOWN_SHAPE, _HEADER, _down_kernel

GATE_UP = mx.fast.metal_kernel(
    name="r21_gate_up",
    input_names=["x", "inds", "weights", "thr", "gw", "gs", "gb", "uw", "us", "ub"],
    output_names=["h"],
    header=_HEADER,
    source="""
    constexpr int TPE = (N + SPT - 1) / SPT;
    constexpr int RB = D / 2;
    constexpr int NG = D / 64;
    uint lane = thread_index_in_simdgroup;
    uint slot = threadgroup_position_in_grid.x / TPE;
    int row0 = (threadgroup_position_in_grid.x % TPE) * SPT + simdgroup_index_in_threadgroup;
    if (row0 >= N) return;
    size_t row = size_t(inds[slot]) * N + row0;
    auto gq = (const device uint8_t*)gw + row * RB;
    auto uq = (const device uint8_t*)uw + row * RB;
    float xs[D / 512][16], xsum[D / 512];
    float acc = 0.0f;
    for (int b = 0; b < D / 512; b++) {
        int k0 = b * 512 + lane * 16;
        xsum[b] = load16<4>(x + k0, xs[b]);
        size_t g = row * NG + k0 / 64;
        acc += float(gs[g]) * qdot16<4>(gq + k0 / 2, xs[b]) + float(gb[g]) * xsum[b];
    }
    float a = glu_act<0>(simd_sum(acc)) * weights[slot];
    if (metal::abs(a) < thr[0]) {
        if (lane == 0) h[slot * N + row0] = T(0);
        return;
    }
    acc = 0.0f;
    for (int b = 0; b < D / 512; b++) {
        int k0 = b * 512 + lane * 16;
        size_t g = row * NG + k0 / 64;
        acc += float(us[g]) * qdot16<4>(uq + k0 / 2, xs[b]) + float(ub[g]) * xsum[b];
    }
    float u = simd_sum(acc);
    if (lane == 0) h[slot * N + row0] = T(a * u);
""",
)

# A threadgroup = one expert slot and 256 outputs; each of its SG simdgroups takes N / SG neurons, a lane 8 outputs.
DOWN_T = mx.fast.metal_kernel(
    name="r21_down_t",
    input_names=["h", "thr", "inds", "tw", "ts", "tb"],
    output_names=["y"],
    source="""
    constexpr int NG = N / 64;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint slot = threadgroup_position_in_grid.x / (D / 256);
    uint i0 = (threadgroup_position_in_grid.x % (D / 256)) * 256 + lane * 8;
    threadgroup float4 part[SG * 64];
    size_t e = inds[slot];
    const device uint* w = tw + e * N * (D / 8) + i0 / 8;
    float4 y0 = 0.0f, y1 = 0.0f;
    constexpr ushort4 mask = ushort4(0x000f, 0x00f0, 0x0f00, 0xf000);
    constexpr float4 pre = float4(1.0f, 1.0f / 16, 1.0f / 256, 1.0f / 4096);
    for (int g = sg * NG / SG; g < int((sg + 1) * NG / SG); g++) {
        float4 a0 = 0.0f, a1 = 0.0f;
        float hsum = 0.0f;
        for (int j = g * 64; j < g * 64 + 64; j++) {
            float v = h[slot * N + j];
            if (metal::abs(v) <= thr[0]) continue;
            uint q = w[j * (D / 8)];
            a0 += v * float4(ushort4(ushort(q)) & mask);
            a1 += v * float4(ushort4(ushort(q >> 16)) & mask);
            hsum += v;
        }
        const device T* s = ts + (e * NG + g) * D + i0;
        const device T* b = tb + (e * NG + g) * D + i0;
        y0 += float4(s[0], s[1], s[2], s[3]) * pre * a0 + float4(b[0], b[1], b[2], b[3]) * hsum;
        y1 += float4(s[4], s[5], s[6], s[7]) * pre * a1 + float4(b[4], b[5], b[6], b[7]) * hsum;
    }
    part[sg * 64 + lane * 2] = y0;
    part[sg * 64 + lane * 2 + 1] = y1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = sg * 32 + lane; k < 64; k += SG * 32) {
        float4 t = 0.0f;
        for (int p = 0; p < SG; p++) t += part[p * 64 + k];
        uint i = (threadgroup_position_in_grid.x % (D / 256)) * 256 + k * 4;
        for (int c = 0; c < 4; c++) atomic_fetch_add_explicit(&y[i + c], t[c], memory_order_relaxed);
    }
""",
    atomic_outputs=True,
)


def transpose_down(q, chunk=8):
    """The codes of down_proj (E, D, N) stored by neuron: (E, N, D), 8 codes per uint32; scales (E, N / 64, D)."""
    E, D, words = q.weight.shape
    shift = mx.arange(0, 32, 4, dtype=mx.uint32)
    parts = []
    for a in range(0, E, chunk):
        codes = ((q.weight[a : a + chunk, ..., None] >> shift) & 15).astype(mx.uint8).reshape(-1, D, words * 8)
        codes = codes.swapaxes(1, 2).reshape(-1, words * 8, D // 8, 8).astype(mx.uint32)
        parts.append((codes << shift).sum(-1).astype(mx.uint32))
        mx.eval(parts[-1])
    out = [mx.concatenate(parts), mx.contiguous(q.scales.swapaxes(1, 2)), mx.contiguous(q.biases.swapaxes(1, 2))]
    mx.eval(out)
    return out


def gate_up(glu, x, inds, weights, thr, spt=2):
    gp, up = glu.gate_proj, glu.up_proj
    K, N, D = inds.size, gp.weight.shape[1], x.shape[-1]
    return GATE_UP(
        inputs=[x, inds.reshape(-1).astype(mx.uint32), weights.reshape(-1), thr, gp.weight, gp.scales, gp.biases, up.weight, up.scales, up.biases],
        template=[("T", x.dtype), ("D", D), ("N", N), ("SPT", spt)],
        grid=(K * -(-N // spt) * 32 * spt, 1, 1), threadgroup=(32 * spt, 1, 1),
        output_shapes=[(K, N)], output_dtypes=[x.dtype],
    )[0]


ZERO = mx.zeros(1)


def down_t(h, inds, t, D, sg=12, thr=ZERO):
    K, N = h.shape
    return DOWN_T(
        inputs=[h, thr, inds.reshape(-1).astype(mx.uint32), *t],
        template=[("T", h.dtype), ("D", D), ("N", N), ("SG", sg)],
        grid=(K * D // 256 * 32 * sg, 1, 1), threadgroup=(32 * sg, 1, 1),
        output_shapes=[(D,)], output_dtypes=[mx.float32], init_value=0,
    )[0]


def down_stock(h, inds, dp, D):
    """The down kernel of #2053 on the same h."""
    K, N = h.shape
    rps, spt = _DOWN_SHAPE
    return _down_kernel(
        inputs=[h, inds.reshape(-1).astype(mx.uint32), dp.weight, dp.scales, dp.biases],
        template=[("T", h.dtype), ("O", mx.float32), ("ACT", 0), ("D", D), ("N", N), ("K", K), ("GS", 64), ("BITS", 4), ("RPS", rps), ("SPT", spt)],
        grid=(-(-D // (rps * spt)) * 32 * spt, 1, 1), threadgroup=(32 * spt, 1, 1),
        output_shapes=[(D,)], output_dtypes=[mx.float32],
    )[0]


@mx.compile
def _sparse(x, inds, weights, thr, thr2, gw, gs, gb, uw, us, ub, tw, ts, tb):
    from types import SimpleNamespace as NS

    glu = NS(gate_proj=NS(weight=gw, scales=gs, biases=gb), up_proj=NS(weight=uw, scales=us, biases=ub))
    h = gate_up(glu, x, inds, weights, thr)
    return down_t(h, inds, (tw, ts, tb), x.shape[-1], thr=thr2).astype(x.dtype).reshape(x.shape)


def sparse_combine(glu, t, thr, x, inds, weights, thr2=ZERO):
    """The weighted expert sum for one token. up is read where score * |silu(gate)| >= thr, down where, in
    addition, score * |silu(gate) * up| > thr2."""
    g, u = glu.gate_proj, glu.up_proj
    return _sparse(x, inds, weights, thr, thr2, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases, *t)


def transpose_linear(q, K):
    """A 4-bit linear layer (D, N) as K blocks of N / K inputs in the layout of transpose_down."""
    D = q.scales.shape[0]
    w, s, b = q.weight.reshape(D, K, -1).swapaxes(0, 1), q.scales.reshape(D, K, -1).swapaxes(0, 1), q.biases.reshape(D, K, -1).swapaxes(0, 1)
    from types import SimpleNamespace as NS

    return transpose_down(NS(weight=mx.contiguous(w), scales=s, biases=b))


@mx.compile
def _linear(x, thr, inds, tw, ts, tb):
    return down_t(x.reshape(inds.size, -1), inds, (tw, ts, tb), ts.shape[-1], sg=8, thr=thr).astype(x.dtype).reshape(*x.shape[:-1], -1)


def sparse_linear(t, thr, x, inds):
    """One token through a transposed linear layer; inputs with |x| <= thr are not read."""
    return _linear(x, thr, inds, *t)
