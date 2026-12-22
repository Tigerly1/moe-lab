"""Round 26: does the compiled one-token step of Kimi K3 in mlx-lm ignore weights changed after its first use?

KimiK3DeltaAttention._step = mx.compile(self._decode_core) closes over the weights, so they are constants of the trace.
One tiny random attention layer; the change goes through the public Module.update.
    cd <mlx-lm checkout> && PYTHONPATH=. python <this file>
"""

from types import SimpleNamespace as NS

import mlx.core as mx
from mlx.utils import tree_map
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.kimi_k3.layers import KimiK3DeltaAttention

args = NS(hidden_size=64, rms_norm_eps=1e-5, linear_attn_config=dict(num_heads=2, head_dim=32, short_conv_kernel_size=4, gate_lower_bound=-5.0, use_full_rank_gate=True))


def new():
    m = KimiK3DeltaAttention(args, 0)
    m.eval()
    return m


mx.random.seed(0)
x, used, donor = mx.random.normal((1, 1, 64)), new(), new()
step = lambda m: m(x, None, ArraysCache(2))
prompt = lambda m: m(mx.concatenate([x, x], axis=1), None, ArraysCache(2))[:, :1]
before = step(used)
mx.eval(before)
used.update(tree_map(lambda a: a, donor.parameters()))  # new weights, after the first one-token step
fresh = new()
fresh.update(donor.parameters())
after, want = step(used), step(fresh)
print("one token, after the update equals a fresh layer with the same weights:", mx.allclose(after, want, atol=1e-5).item())
print("one token, after the update equals the output of the OLD weights:      ", mx.array_equal(after, before).item())
print("prompt path (T = 2) follows the new weights:                            ", mx.allclose(prompt(used), prompt(fresh), atol=1e-5).item())
