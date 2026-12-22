"""Round 29: the full attention of Qwen4 for one token.

  prep   norm and RoPE of the queries, the new key and the index queries, and the key of the block that ends here
Then, when the cache is longer than the indexer budget (2048 tokens):
  pick   relu, sum over the 4 index heads, scale, and the 512 best key blocks in the order of MLX's stable sort
  read   the first pass of MLX's two-pass attention; reads the picked keys and values where they are in the cache
  join   the second pass, times the sigmoid of the output gate
Stock does this in about 20 dependent dispatches and copies the picked keys and values. The projections,
cache updates and the score matmul stay stock. The bits follow sdpa_vector_2pass of MLX 0.33.0 (MIT, Apple) for a chip
whose architecture name ends in 's' (M4 Pro: applegpu_g16s), where 2,052 keys give 128 partial sums.
"""

import math
from pathlib import Path

import mlx.core as mx
from mlx_lm.kernels.common import scalar

BLOCKS, SHARE, MAX_PICK = 128, 2, 2048

_HEADER = """
template <typename T>
inline T att_sigmoid(T x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}
"""

# One threadgroup of two simdgroups per vector: 16 queries and 2 keys of 256, then 4 index queries and the block key of
# 128, which need one simdgroup. The norm is rms_single_row of MLX and the rotation rope_single, both rounded to T.
_PREP = """
    int v = threadgroup_position_in_grid.y;
    int sg = simdgroup_index_in_threadgroup;
    int lane = thread_index_in_simdgroup;
    bool wide = v < 18;
    int D = wide ? 256 : 128;
    if (!wide && sg > 0) {
        return;
    }
    const device T* x = v < 16 ? qg + v * 512 : v < 18 ? k + (v - 16) * 256 : qk + (v - 18) * 128;
    const device T* w = v < 16 ? wq : v < 18 ? wk : v < 22 ? wiq : wik;
    const device T* old = raw + size_t(offset - 3) * 128;  // the three raw keys before the new one, which is x
    threadgroup T vals[256];
    int first = sg * 128 + lane * 4;
    float acc = 0;
    for (int i = 0; i < 4; i++) {
        int e = first + i;
        T xi = x[e];
        if (v == 22) {
            float sum = 0;
            sum += float(old[e]);
            sum += float(old[128 + e]);
            sum += float(old[256 + e]);
            sum += float(x[e]);
            xi = static_cast<T>(sum * 0.25f);
        }
        vals[e] = xi;
        float f = xi;
        acc += f * f;
    }
    acc = simd_sum(acc);
    threadgroup float sums[2];
    if (lane == 0) {
        sums[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wide) {
        acc = sums[0] + sums[1];
    }
    float inv = metal::precise::rsqrt(acc / uint(D) + eps);
    float L = scale * static_cast<float>(v == 22 ? offset - 3 : offset);
    for (int i = 0; i < 4; i++) {
        int e = first + i;
        T y = w[e] * static_cast<T>(static_cast<float>(vals[e]) * inv);
        if (e < 2 * PAIRS) {
            int a = e % PAIRS;
            float d = static_cast<float>(a) / static_cast<float>(PAIRS);
            float theta = L * metal::exp2(-d * log_base);
            float c = metal::fast::cos(theta);
            float s = metal::fast::sin(theta);
            float x1 = static_cast<float>(T(w[a] * static_cast<T>(static_cast<float>(vals[a]) * inv)));
            float x2 = static_cast<float>(T(w[a + PAIRS] * static_cast<T>(static_cast<float>(vals[a + PAIRS]) * inv)));
            y = static_cast<T>(e < PAIRS ? x1 * c - x2 * s : x1 * s + x2 * c);
        }
        if (v < 16) {
            q[v * 256 + e] = y;
        } else if (v < 18) {
            key[(v - 16) * 256 + e] = y;
        } else if (v < 22) {
            iq[(v - 18) * 128 + e] = static_cast<float>(y);
        } else {
            block[e] = y;
        }
    }
"""

# The sort of the installed MLX itself (sort.h up to its kernels): stable, one threadgroup, up to 2048 blocks.
_SORT = (Path(mx.__file__).parent / "include/mlx/backend/metal/kernels/sort.h").read_text().split("// Kernel sort")[0]
_PICK = """
    int n = s_shape[3];
    threadgroup float score[TG * 4];
    threadgroup uint order[TG * 4];
    uint3 lid = thread_position_in_threadgroup;
    for (int j = lid.x; j < TG * 4; j += TG) {
        float sum = 0;
        for (int h = 0; h < 4 && j < n; h++) {
            sum += metal::max(s[h * n + j], 0.0f);
        }
        score[j] = j < n ? -(sum / root) : metal::numeric_limits<float>::quiet_NaN();
        order[j] = j;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    BlockMergeSort<float, uint, true, TG, 4, LessThan<float>>::sort(score, order, n, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = lid.x; j < K; j += TG) {
        ids[j] = order[j];
    }
"""

_READ = """
    constexpr int PER = 8;  // 256 values on 32 lanes
    int kv = threadgroup_position_in_grid.x;
    int block = threadgroup_position_in_grid.z;
    int head0 = kv * 8 + thread_position_in_threadgroup.y * SHARE;
    uint lane = thread_index_in_simdgroup;
    size_t cap = keys_shape[2];
    const device T* kp = keys + kv * cap * 256 + lane * PER;
    const device T* vp = values + kv * cap * 256 + lane * PER;
    float q_[SHARE][PER];
    float o[SHARE][PER];
    float max_score[SHARE];
    float sum_exp[SHARE];
    for (int h = 0; h < SHARE; h++) {
        max_score[h] = -metal::numeric_limits<float>::max();
        sum_exp[h] = 0;
        for (int j = 0; j < PER; j++) {
            q_[h][j] = scale * q[(head0 + h) * 256 + lane * PER + j];
            o[h][j] = 0;
        }
    }
    for (int i = block; i < (K + 1) * 4; i += BLOCKS) {
        // The picked blocks, then the block of the token itself, of which the end may not exist yet.
        int b = i / 4;
        int tok = (b < K ? int(ids[b]) : kv_len / 4) * 4 + i % 4;
        if (tok >= kv_len) {
            continue;
        }
        // SHARE heads use one read of the key and the value.
        float k_[PER];
        float v_[PER];
        for (int j = 0; j < PER; j++) {
            k_[j] = kp[size_t(tok) * 256 + j];
        }
        for (int j = 0; j < PER; j++) {
            v_[j] = vp[size_t(tok) * 256 + j];
        }
        for (int h = 0; h < SHARE; h++) {
            float score = 0;
            for (int j = 0; j < PER; j++) {
                score += q_[h][j] * k_[j];
            }
            score = simd_sum(score);
            float new_max = metal::max(max_score[h], score);
            float factor = metal::fast::exp(max_score[h] - new_max);
            float exp_score = metal::fast::exp(score - new_max);
            max_score[h] = new_max;
            sum_exp[h] = sum_exp[h] * factor + exp_score;
            for (int j = 0; j < PER; j++) {
                o[h][j] = o[h][j] * factor + exp_score * v_[j];
            }
        }
    }
    for (int h = 0; h < SHARE; h++) {
        int slot = (head0 + h) * BLOCKS + block;
        if (lane == 0) {
            sums[slot] = sum_exp[h];
            maxs[slot] = max_score[h];
        }
        for (int j = 0; j < PER; j++) {
            parts[slot * 256 + lane * PER + j] = static_cast<T>(o[h][j]);
        }
    }
"""

_JOIN = """
    constexpr int PER = 8;
    int head = threadgroup_position_in_grid.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    threadgroup float shared[32 * 32];
    float o[PER] = {0};
    const device T* p = parts + head * BLOCKS * 256 + sg * 256 + lane * PER;
    const device float* sm = sums + head * BLOCKS;
    const device float* mx_ = maxs + head * BLOCKS;
    float sum_exp = 0.0;
    float max_score = -metal::numeric_limits<float>::max();
    for (int b = 0; b < BLOCKS / 32; ++b) {
        max_score = metal::max(max_score, mx_[lane + 32 * b]);
    }
    max_score = simd_max(max_score);
    for (int b = 0; b < BLOCKS / 32; ++b) {
        float factor = metal::fast::exp(mx_[lane + 32 * b] - max_score);
        sum_exp += factor * sm[lane + 32 * b];
    }
    sum_exp = simd_sum(sum_exp);
    for (int b = 0; b < BLOCKS / 32; ++b) {
        float factor = metal::fast::exp(mx_[sg + 32 * b] - max_score);
        for (int i = 0; i < PER; i++) {
            o[i] += factor * static_cast<float>(p[i]);
        }
        p += 32 * 256;
    }
    for (int i = 0; i < PER; i++) {
        shared[lane * 32 + sg] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(shared[sg * 32 + lane]);
        o[i] = sum_exp == 0 ? o[i] : (o[i] / sum_exp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        for (int i = 0; i < PER; i++) {
            int at = head * 256 + sg * PER + i;
            out[at] = static_cast<T>(o[i]) * att_sigmoid<T>(gate[at]);
        }
    }
"""

prep = mx.fast.metal_kernel(name="att_prep", source=_PREP, output_names=["q", "key", "iq", "block"],
                            input_names=["qg", "k", "qk", "raw", "wq", "wk", "wiq", "wik", "offset", "eps", "scale", "log_base"])
pick = mx.fast.metal_kernel(name="att_pick", input_names=["s", "root"], output_names=["ids"], header=_SORT, source=_PICK)
read = mx.fast.metal_kernel(name="att_read", input_names=["q", "keys", "values", "ids", "kv_len", "scale"],
                            output_names=["parts", "sums", "maxs"], source=_READ)
join = mx.fast.metal_kernel(name="att_join", input_names=["parts", "sums", "maxs", "gate"], output_names=["out"],
                            header=_HEADER, source=_JOIN)


def supported(att, cache):
    ix = att.indexer
    return (
        mx.device_info()["architecture"].endswith("s") and mx.__version__.startswith("0.33.0")
        and (att.n_heads, att.n_kv_heads, att.head_dim, ix.n_heads, ix.compress_ratio, ix.block_topk) == (16, 2, 256, 4, 4, 512)
        and all(r.dims == 64 and r.base == att.rope.base and r.scale == 1.0 and not r.traditional for r in (att.rope, ix.rope))
        and len({m.eps for m in (att.q_norm, att.k_norm, ix.q_layernorm, ix.k_layernorm)}) == 1 and att.sparse_attention and isinstance(cache[0].offset, int) and getattr(cache[1], "left_padding", None) is None
        and not hasattr(cache[0], "bits")
    )


def pick_blocks(s, k):
    n = s.shape[3]
    if n > MAX_PICK:  # as stock
        return mx.argpartition(-(mx.maximum(s, 0).sum(axis=1) / 128**0.5), k - 1, axis=-1)[0, 0, :k]
    tg = 256 if n <= 1024 else 512
    return pick(inputs=[s, scalar(128**0.5)], template=[("K", k), ("TG", tg)], grid=(tg, 1, 1), threadgroup=(tg, 1, 1),
                output_shapes=[(k,)], output_dtypes=[mx.uint32])[0]


def attend(q, keys, values, ids, kv_len, scale, gate):
    t = [("T", q.dtype), ("BLOCKS", BLOCKS)]
    parts = read(inputs=[q, keys, values, ids, scalar(kv_len, mx.int32), scalar(scale)], template=t + [("K", ids.size), ("SHARE", SHARE)],
                 grid=(64, 8 // SHARE, BLOCKS), threadgroup=(32, 8 // SHARE, 1), output_shapes=[(16, BLOCKS, 256), (16, BLOCKS), (16, BLOCKS)],
                 output_dtypes=[q.dtype, mx.float32, mx.float32])
    return join(inputs=[*parts, gate], template=t, grid=(1024 * 16, 1, 1), threadgroup=(1024, 1, 1),
                output_shapes=[(1, 1, 4096)], output_dtypes=[q.dtype])[0]


def attention_token(att, x, cache):
    """Attention.__call__ for one token; the stock one for what the kernels do not support."""
    kv, idx = cache[0], cache[1]
    ix, offset = att.indexer, kv.offset
    if x.shape[:2] != (1, 1) or not supported(att, cache) or offset < 3:
        return att(x, None, cache)
    n, T = offset + 1, x.dtype
    qg, qk = att.q_proj(x), ix.index_qk_proj(x)
    q, k, iq, block = prep(
        inputs=[qg, att.k_proj(x), qk, idx.keys, att.q_norm.weight, att.k_norm.weight, ix.q_layernorm.weight, ix.k_layernorm.weight,
                scalar(offset, mx.int32), scalar(att.q_norm.eps), scalar(1.0), scalar(math.log2(att.rope.base))],
        template=[("T", T), ("PAIRS", att.rope.dims // 2)], grid=(64, 23, 1), threadgroup=(64, 1, 1),
        output_shapes=[(1, 16, 1, 256), (1, 2, 1, 256), (1, 4, 1, 128), (1, 1, 1, 128)], output_dtypes=[T, T, mx.float32, T])
    keys, values = kv.update_and_fetch(k, att.v_proj(x).reshape(1, 2, 1, 256))
    idx.update_and_fetch(qk[..., 512:][:, None], block)
    gate = mx.contiguous(qg.reshape(1, 1, 16, 2, 256)[..., 1, :]).reshape(1, 1, -1)
    if n <= ix.token_budget:
        kv.keys = mx.depends(kv.keys, (idx.keys, idx.values))  # as stock
        out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=att.scale, mask=None)
        return att.o_proj(out.reshape(1, 1, -1) * mx.sigmoid(gate))
    blocks = idx.values[:, 0, 3 : n // 4 * 4 : 4]
    ids = pick_blocks(iq @ blocks[:, None].astype(mx.float32).swapaxes(-1, -2), ix.block_topk)
    return att.o_proj(attend(q, kv.keys, kv.values, ids, n, att.scale, gate))
