"""Round 26: one token through Qwen4 with the fused hyper-connections (r26_hyper.py), layers traced once.

The output of a block is not added to the streams at once: (h, x, inject) goes on, and the next add_norm adds it. The
n-gram layer reads the streams, so before it they are added. supported() lists what the kernels assume; anything else,
a batch, more than one token or a first token without state takes the stock path. Make a new Step after changing weights.
"""

import mlx.core as mx
import r26_hyper as fused
from r26_delta import gated_delta_token
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.qwen4_exp import layers, model as qwen4

stock_model = qwen4.Qwen4ExpModel.__call__


class _State(list):
    lengths = None

    def advance(self, n):
        pass


def _linear(layer, h, x, inj, conv, state):
    cache = _State([conv, state])
    h, x, inj = fused.residual(layer.attn_hyper_connection, h, x, inj)
    x = layer.linear_attn(x, None, cache)
    return *_mlp(layer, h, x, inj), cache[0], cache[1]


def _linear_fused(layer, h, x, inj, conv, state):
    cache, net = _State([conv, state]), layer.linear_attn
    h, x, inj = fused.residual(layer.attn_hyper_connection, h, x, inj)
    x = net.out_proj(gated_delta_token(net, x, cache))
    return *_mlp(layer, h, x, inj), cache[0], cache[1]


def _pre(layer, h, x, inj):
    return fused.residual(layer.attn_hyper_connection, h, x, inj)


def _mlp(layer, h, x, inj):
    h, x, inj = fused.residual(layer.mlp_hyper_connection, h, x, inj)
    return h, layer.mlp(x), inj


def supported(model):
    """The kernels are written for this shape of the model: 4-bit affine weights in groups of 64, bf16, heads of 128."""
    def q4(l):
        return getattr(l, "mode", None) == "affine" and (l.bits, l.group_size) == (4, 64) and "bias" not in l and l.scales.dtype == mx.bfloat16

    for l in {id(l): l for l in model.layers}.values():
        m, glu = l.mlp, l.mlp.switch_mlp
        qs = [glu.gate_proj, glu.up_proj, glu.down_proj, m.shared_expert.gate_proj, m.shared_expert.up_proj, m.shared_expert.down_proj, m.shared_expert_gate]
        for r in (l.attn_hyper_connection, l.mlp_hyper_connection):
            qs += [r.input_mix_weight_down, r.input_mix_weight_up]
        if l.layer_type == "linear_attention":
            n = l.linear_attn
            qs += [n.in_proj_qkv, n.in_proj_z, n.in_proj_b, n.in_proj_a]
            if (n.dk, n.dv, n.conv_kernel_size, n.norm.activation) != (128, 128, 4, "sigmoid"):
                return False
        ex, sh = glu.gate_proj.weight.shape, m.shared_expert.gate_proj.weight.shape
        if not all(map(q4, qs)) or ex[1] % 512 or ex[1] != sh[0] or m.gate.weight.shape[1] % 512 or "bias" in m.gate:
            return False
    return True


class Step:
    """The compiled pieces; all layers of a kind share a trace, their parameters are inputs."""

    def __init__(self, moe=None, delta=False, attention=lambda att, x, cache: att(x, None, cache),
                 ngram=lambda ple, h, ids, cache: ple(h, ids, cache)):
        self.attention, self.ngram = attention, ngram
        self.moe, self.linear, self.fns, self.params = moe, _linear_fused if delta else _linear, {}, {}
        self.ok = {}

    @staticmethod
    def arrays(layer):
        return [(k, v) for k, v in tree_flatten(layer.parameters()) if not k.startswith("ple.")]

    def fits(self, model, ids, cache):
        if id(model) not in self.ok:
            self.ok[id(model)] = supported(model)
        return self.ok[id(model)] and ids.shape == (1, 1) and cache is not None and all(
            l.layer_type != "linear_attention" or (c[0] is not None and c[1] is not None and c.lengths is None and getattr(c, "left_padding", None) is None)
            for l, c in zip(model.layers, cache)
        )

    def call(self, fn, layer, *args):
        if fn not in self.fns:
            names = [k for k, _ in self.arrays(layer)]

            def traced(params, *args):
                old, old_moe = layer.parameters(), layers.SparseMoeBlock.__call__
                layer.update(tree_unflatten(list(zip(names, params))))
                layers.SparseMoeBlock.__call__ = self.moe or old_moe
                out = fn(layer, *args)
                layer.update(old)
                layers.SparseMoeBlock.__call__ = old_moe
                return out

            self.fns[fn] = mx.compile(traced)
        if id(layer) not in self.params:
            self.params[id(layer)] = [v for _, v in self.arrays(layer)]
        return self.fns[fn](self.params[id(layer)], *args)

    def __call__(self, model, ids, cache=None, input_embeddings=None):
        if not self.fits(model, ids, cache):
            return stock_model(model, ids, cache, input_embeddings)
        h = model.embed_tokens(ids) if input_embeddings is None else input_embeddings
        h = mx.tile(h, (1, 1, model.hc))
        x, inj = mx.zeros((1, 1, h.shape[-1] // model.hc), h.dtype), mx.zeros((model.hc,), h.dtype)
        for layer, c in zip(model.layers, cache, strict=True):
            if layer.ple is not None:
                h = layers._inject(h, x, inj[None, None])
                h = h + self.ngram(layer.ple, h, ids, c)
                x, inj = mx.zeros_like(x), mx.zeros_like(inj)
            if layer.layer_type == "linear_attention":
                h, x, inj, c[0], c[1] = self.call(self.linear, layer, h, x, inj, c[0], c[1])
                c.advance(1)
            else:
                h, x, inj = self.call(_pre, layer, h, x, inj)
                h, x, inj = self.call(_mlp, layer, h, self.attention(layer.self_attn, x, c), inj)
        return model.hyper_connection_mixer(layers._inject(h, x, inj[None, None]))
