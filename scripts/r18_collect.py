"""Round 18: hidden states and router weights of a real MoE model without holding the model in memory.

The checkpoint is opened lazily and each decoder layer is evaluated, used on every text, and dropped, so the
peak memory is about one layer (~0.4 GB for Qwen3-30B-A3B-4bit), not 17 GB.
Saves, for each text (three for calibration, or the held-out set):
  hidden_<text>   (T, D) float16   input of lm_head
  router_<text>   (layers, T, k) float16   the k softmax weights as the model uses them, descending
  tokens_<text>   (T,)

    cd <mlx-lm checkout> && HF_HUB_OFFLINE=1 PYTHONPATH=. python <this file> out.npz [heldout]
"""

import glob
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.utils import load_model, load_tokenizer

LAB = Path(__file__).resolve().parent.parent
SNAP = Path(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--Qwen3-30B-A3B-4bit/snapshots/*/"))[0])
T = 1024
TEXTS = {
    "english": Path("README.md"),
    "code": Path("mlx_lm/generate.py"),
    "polish": LAB / "docs/WYJASNIENIE.md",
}
if sys.argv[2:] == ["heldout"]:  # other documents than the calibration ones
    TEXTS = {
        "english": Path("mlx_lm/LORA.md"),
        "legal": Path("LICENSE"),
        "code": Path("mlx_lm/server.py"),
        "metal": Path("mlx_lm/kernels/switch_glu_batch.py"),
        "polish": sorted((LAB / "docs/thesis").glob("rozdzial1*"))[0],
    }


def main():
    mx.set_cache_limit(256 << 20)
    t0 = time.perf_counter()
    model, _ = load_model(SNAP, lazy=True)
    model.eval()
    tokenizer = load_tokenizer(SNAP)
    out, hs = {}, {}
    for name, path in TEXTS.items():
        ids = tokenizer.encode(path.read_text())[:T]
        out[f"tokens_{name}"] = np.array(ids, np.int32)
        hs[name] = model.model.embed_tokens(mx.array(ids)[None])
        mx.eval(hs[name])
    router = {name: [] for name in TEXTS}
    k = model.args.num_experts_per_tok
    for i in range(len(model.model.layers)):
        layer = model.model.layers[i]
        for name, h in hs.items():
            mask = create_attention_mask(h, None)
            a = h + layer.self_attn(layer.input_layernorm(h), mask, None)
            x = layer.post_attention_layernorm(a)
            p = mx.softmax(layer.mlp.gate(x), axis=-1, precise=True)
            top = mx.sort(p, axis=-1)[0, :, -k:][:, ::-1].astype(mx.float32)
            top = top / top.sum(axis=-1, keepdims=True)  # norm_topk_prob
            hs[name] = a + layer.mlp(x)
            mx.eval(hs[name], top)
            router[name].append(np.array(top, np.float16))
        model.model.layers[i] = None  # frees this layer's weights
        del layer
        mx.clear_cache()
    for name, h in hs.items():
        h = model.model.norm(h)[0].astype(mx.float32)
        out[f"hidden_{name}"] = np.array(h, np.float16)
        out[f"router_{name}"] = np.stack(router[name])
    np.savez(sys.argv[1], **out)
    print({k: v.shape for k, v in out.items()})
    print(f"{time.perf_counter() - t0:.0f} s, peak {mx.get_peak_memory() / 1e9:.2f} GB")


main()
