"""Round 25: a Qwen4 decoder layer as one compiled function for one token.

mlx-lm builds the graph of every layer again for every token: about 5,700 small operations per step. Here a layer is
traced once; all layers of a kind share the trace, their weights and recurrent state are inputs. mx.compile also
fuses neighbouring elementwise operations into one kernel. The math is the same.
  linear-attention layer   the whole layer
  full-attention layer     everything but the attention itself, whose KV cache keeps a Python offset
"""

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.qwen4_exp import layers

stock_layer = layers.DecoderLayer.__call__
_fns, _params = {}, {}


class _State(list):
    lengths = None

    def advance(self, n):
        pass


def _compiled(key, module, fn):
    """fn(*arrays), traced with the parameters of `module` as inputs."""
    if key not in _fns:
        names = [k for k, _ in tree_flatten(module.parameters())]

        def traced(params, *args):
            old = module.parameters()
            module.update(tree_unflatten(list(zip(names, params))))
            out = fn(module, *args)
            module.update(old)
            return out

        _fns[key] = mx.compile(traced)
    if id(module) not in _params:
        _params[id(module)] = [v for _, v in tree_flatten(module.parameters())]
    return lambda *args: _fns[key](_params[id(module)], *args)


def _linear(layer, h, conv, state):
    cache = _State([conv, state])
    h = stock_layer(layer, h, mask=None, conv_mask=None, cache=cache, ids=None)
    return h, cache[0], cache[1]


def _mlp(layer, h):
    x, inject = layer.mlp_hyper_connection(h)
    return layers._inject(h, layer.mlp(x), inject)


def _pre(layer, h):
    return layer.attn_hyper_connection(h)


def compiled_layer(self, h, *, mask, conv_mask, cache, ids):
    if h.shape[:2] != (1, 1) or self.ple is not None or cache is None:
        return stock_layer(self, h, mask=mask, conv_mask=conv_mask, cache=cache, ids=ids)
    # a benchmark swaps these, so they are part of the key
    moe = layers.SparseMoeBlock.__call__, layers.GatedResidual.__call__, layers.GatedDeltaNet.__call__
    if self.layer_type == "linear_attention":
        h, cache[0], cache[1] = _compiled((moe, "linear"), self, _linear)(h, cache[0], cache[1])
        cache.advance(1)
        return h
    x, inject = _compiled((moe, "pre"), self, _pre)(h)
    h = layers._inject(h, self.self_attn(x, mask, cache), inject)
    return _compiled((moe, "mlp"), self, _mlp)(h)
