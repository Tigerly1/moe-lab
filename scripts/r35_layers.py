"""Round 35: the kernels of rounds 26 to 34 against mlx-lm on all layers of the real Qwen4, without loading the model.

A layer needs only the output of the layer before it, so one layer is in memory at a time (0.5 GB): first the prompt and
the next N tokens of a real text through stock, then the same N tokens through the kernels, then the next layer. The 12 GB
of n-gram tables stay on disk and both arms read the few rows they need, so the lookup kernel is not part of this check.
This gives bits, not speed. BREAK=1 puts a broken expert sum in: it must be found.

    ram.py 5 r35_layers.py <model folder> <out.json>        env CTX, N, LAYERS, BREAK
"""

import copy
import glob
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen4_exp import config, layers, model as qwen4

sys.path.insert(0, str(Path(__file__).parent))
import r29_ngram
import r33_qwen4 as o
from r26_model import supported
from r27_full_qwen4 import ROOT, load_tokenizer
from r29_attention import attention_token
from r34_qwen4 import Step, flush

CTX, N, BREAK = int(os.environ.get("CTX", 46)), int(os.environ.get("N", 16)), os.environ.get("BREAK") == "1"


class Table(nn.Module):
    """Rows of a 4-bit embedding, read from the file when asked for."""

    def __init__(self, name, files):
        super().__init__()
        self.parts = tuple(np.memmap(f, {"U32": np.uint32, "BF16": np.uint16}[t], "r", at, tuple(shape)) for f, t, at, shape in (files[f"{name}.{a}"] for a in ("weight", "scales", "biases")))
        assert all(isinstance(p, np.memmap) for p in self.parts)

    def __call__(self, ids):
        w, s, b = (mx.array(np.array(p[np.array(ids)])) for p in self.parts)
        return mx.dequantize(w, s.view(mx.bfloat16), b.view(mx.bfloat16), group_size=64, bits=4)


def headers(path):
    out = {}
    for f in sorted(glob.glob(str(path / "model-*.safetensors"))):
        with open(f, "rb") as b:
            n = int.from_bytes(b.read(8), "little")
            out |= {k: (f, v["dtype"], 8 + n + v["data_offsets"][0], v["shape"]) for k, v in json.loads(b.read(n)).items() if k != "__metadata__"}
    return out


def lazy_model(path):
    """r27_full_qwen4.load, but nothing is read yet."""
    cfg, w = json.loads((path / "config.json").read_text()), {}
    m = qwen4.Model(config.ModelArgs.from_dict({"model_type": "qwen4_exp", "text_config": cfg["text_config"]}))
    for f in sorted(glob.glob(str(path / "model-*.safetensors"))):
        w |= mx.load(f)
    w, q, files = m.sanitize(w), cfg["quantization"], headers(path)
    nn.quantize(m, group_size=q["group_size"], bits=q["bits"], class_predicate=lambda p, l: hasattr(l, "to_quantized") and f"{p}.scales" in w)
    m.load_weights(list(w.items()), strict=True)
    m.eval()
    for i, l in enumerate(m.layers):
        if l.ple is not None:
            e = l.ple.ple_embedding
            e.ngram_embedding = [Table(f"model.layers.{i}.ple.ple_embedding.ngram_embedding.{h}", files) for h in range(len(e.ngram_embedding))]
    return m


def differ(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    v = {2: mx.uint16, 4: mx.uint32, 8: mx.uint64}[a.itemsize]
    return (mx.contiguous(a).view(v) != mx.contiguous(b).view(v)).sum().item()


def main():
    path = Path(sys.argv[1])
    m = lazy_model(path)
    text = load_tokenizer(path).encode("".join((ROOT / "docs" / f).read_text() for f in ("RESEARCH.md", "RESULTS.md", "ACHIEVEMENTS.md")))[: CTX + N + 1]
    assert len(text) == CTX + N + 1
    ids, core, hc = [mx.array([t]) for t in ([[x] for x in text[CTX : CTX + N]])], m.model, m.model.hc
    ids = [i.reshape(1, 1) for i in ids]
    r29_ngram.supported, r29_ngram.embedding = lambda ple: True, lambda e, i, cache: e(i, cache)
    if BREAK:
        a, b = "float total = 0;", "total = total + q;"
        assert o.LAST_SRC.count(a) == o.LAST_SRC.count(b) == 1
        o.LAST = o._kernel("r35_broken", ["h", "inds", "weights", "shared", "sg", "dw", "ds", "db"], ["y"],
                           o.LAST_SRC.replace(a, "T total = 0;").replace(b, "total = static_cast<T>(total + q);"))
    step, caches = Step(o.block, attention_token, r29_ngram.ngram_token), make_prompt_cache(m)
    chunks = [mx.array(text[i : min(i + 512, CTX)])[None] for i in range(0, CTX, 512)]
    embed = lambda i: mx.tile(core.embed_tokens(i), (1, 1, hc))
    prompt, want = [embed(c) for c in chunks], [embed(i) for i in ids]
    mx.eval(prompt, want)
    zero = mx.zeros((1, 1, want[0].shape[-1] // hc), want[0].dtype), mx.zeros((hc,), want[0].dtype)
    got = [(h, *zero) for h in want]
    core.embed_tokens = None
    out = {"context": CTX, "tokens": N, "broken": BREAK, "layers": []}
    for i in range(int(os.environ.get("LAYERS", len(core.layers)))):
        l, c = core.layers[i], caches[i]
        mx.eval(l.parameters())
        full = l.layer_type == "full_attention"
        assert supported(SimpleNamespace(layers=[l]))

        def stock(h, ids):
            return l(h, mask=qwen4.create_attention_mask(h, cache=c[0]) if full else None, conv_mask=None, cache=c, ids=ids)

        for j, t in enumerate(chunks):
            prompt[j] = stock(prompt[j], t)
            mx.eval(prompt[j], c.state)
        mine = copy.deepcopy(c)
        for j, t in enumerate(ids):
            want[j] = stock(want[j], t)
            mx.eval(want[j], c.state)
        bad = 0
        for j, t in enumerate(ids):
            got[j] = step.layer(l, j + i, *got[j], t, mine)
            mx.eval(got[j], mine.state, getattr(mine, "late", []))
            h, x, inj = got[j]
            bad += differ(layers._inject(h, x, inj[None, None]), want[j])
        flush([mine])
        a, b = ([(k, v) for k, v in tree_flatten(z.state) if isinstance(v, mx.array)] for z in (mine, c))
        assert a and [k for k, _ in a] == [k for k, _ in b]
        state = sum(differ(x, y) for (_, x), (_, y) in zip(a, b, strict=True))
        out["layers"].append({"layer": i, "type": l.layer_type, "n-gram": l.ple is not None, "output": bad, "state": state})
        if bad or state or i % 8 == 0 or l.ple is not None:
            print(f"layer {i:2d} {l.layer_type:17s}{' n-gram' if l.ple is not None else '':8s}values that differ: output {bad}, state {state}   {mx.get_active_memory() / 1e9:.1f} GB", flush=True)
        core.layers[i], caches[i] = None, None
        step.params.clear()  # keyed by id(layer), and the layer goes away
        del l, c, mine, a, b
    if len(out["layers"]) == len(core.layers):
        head = lambda h: m.lm_head(core.hyper_connection_mixer(h))
        lp, wrong = [], 0
        for j, ((h, x, inj), w) in enumerate(zip(got, want)):
            a, b = head(layers._inject(h, x, inj[None, None])), head(w)
            wrong += differ(a, b)
            lp.append(nn.log_softmax(b.astype(mx.float32))[0, 0, text[CTX + j + 1]].item())
        out |= {"logits": wrong, "mean_probability_of_the_real_next_token": float(np.exp(np.mean(lp)))}
        print(f"logits that differ: {wrong}; geometric mean probability of the real next token {out['mean_probability_of_the_real_next_token']:.3f} (chance 0.000004)")
    out["peak_gb"] = mx.get_peak_memory() / 1e9
    n = sum(1 for r in out["layers"] if not r["output"] and not r["state"])
    print(f"context {CTX}, {N} tokens: {n} of {len(out['layers'])} layers equal, peak {out['peak_gb']:.1f} GB")
    Path(sys.argv[2]).parent.mkdir(exist_ok=True)
    json.dump(out, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
