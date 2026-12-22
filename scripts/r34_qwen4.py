"""Round 34 on Qwen4: the late state of r34_late_state.py in the step of r26_model.py. Same bits.

Use Step(moe, attention=..., ngram=...) in place of r26_model.Step(moe, True, ...); flush(cache) before other code
reads the cache."""

import mlx.core as mx
import r26_delta as gd
import r26_hyper as fused
import r26_model as base
from r34_late_state import EVERY, delta, flush, kernels
from mlx_lm.models.qwen4_exp import layers

STAY, WRITE = kernels(gd._STEP_SOURCE, "_q4")


def _part(write):
    def linear(layer, h, x, inj, conv, state, *late):
        h, x, inj = fused.residual(layer.attn_hyper_connection, h, x, inj)
        x, conv, new = delta(layer.linear_attn, x, conv, state, late, write, STAY, WRITE)
        return *base._mlp(layer, h, x, inj), conv, *new

    return linear


class Step(base.Step):
    def __init__(self, moe, attention, ngram):
        super().__init__(moe, True, attention, ngram)
        self.late = {w: _part(w) for w in (False, True)}
        self.turn = 0

    def __call__(self, model, ids, cache=None, input_embeddings=None):
        if input_embeddings is not None or not self.fits(model, ids, cache):
            flush(cache or [])
            return base.stock_model(model, ids, cache, input_embeddings)
        h = mx.tile(model.embed_tokens(ids), (1, 1, model.hc))
        x, inj = mx.zeros((1, 1, h.shape[-1] // model.hc), h.dtype), mx.zeros((model.hc,), h.dtype)
        self.turn += 1
        for i, (l, c) in enumerate(zip(model.layers, cache, strict=True)):
            h, x, inj = self.layer(l, self.turn + i, h, x, inj, ids, c)
        return model.hyper_connection_mixer(layers._inject(h, x, inj[None, None]))

    def layer(self, l, turn, h, x, inj, ids, c):
        if l.ple is not None:
            h = layers._inject(h, x, inj[None, None])
            h = h + self.ngram(l.ple, h, ids, c)
            x, inj = mx.zeros_like(x), mx.zeros_like(inj)
        if l.layer_type == "linear_attention":
            late = getattr(c, "late", [])
            write = turn % EVERY == 0 or len(late) == 3 * (EVERY - 1)
            h, x, inj, c[0], *new = self.call(self.late[write], l, h, x, inj, c[0], c[1], *late)
            if write:
                c[1], c.late = new[0], []
            else:
                c.late = late + new
            c.advance(1)
            return h, x, inj
        h, x, inj = self.call(base._pre, l, h, x, inj)
        return self.call(base._mlp, l, h, self.attention(l.self_attn, x, c), inj)
