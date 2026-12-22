"""Round 28: is the gap between one-token and two-token steps of stock mlx-lm only rounding? First 12 layers of the full
Qwen4 with its real embedding, once with the bf16 numbers of the checkpoint and once with every float in float32.

If it is rounding, both widths agree closely in float32. If not, the two paths compute different things.

    cd <mlx-lm main checkout> && PYTHONPATH=. python <this file> <model folder> out.json
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_map
from mlx_lm.models.cache import make_prompt_cache

sys.path.insert(0, str(Path(__file__).parent))
import r27_full_qwen4 as r27

LAYERS, PROMPT, STEPS = 12, 200, 48


def load_part(path):
    """r27.load, but the layers after LAYERS are dropped before anything is read from disk."""
    flat = r27.tree_flatten
    r27.tree_flatten = lambda p: []
    m = r27.load(path)
    r27.tree_flatten = flat
    m.model.layers = m.model.layers[:LAYERS]
    return m


def main():
    m, tok = load_part(Path(sys.argv[1])), r27.load_tokenizer(Path(sys.argv[1]))
    ids = tok.encode((Path(__file__).parent.parent / "docs/RESULTS.md").read_text())[: PROMPT + STEPS]

    def run(width):
        cache, rows = make_prompt_cache(m), []
        mx.eval(m.model(mx.array(ids[:PROMPT])[None], cache=cache))
        for i in range(PROMPT, PROMPT + STEPS, width):
            y = m.model(mx.array(ids[i : i + width])[None], cache=cache)
            mx.eval(y)
            rows.append(y[0])
        r27.guard()
        return mx.concatenate(rows).astype(mx.float32)

    low = {w: run(w) for w in (1, 2, 4)}
    m.update(tree_map(lambda a: a.astype(mx.float32) if mx.issubdtype(a.dtype, mx.floating) else a, m.parameters()))
    ref = {w: run(w) for w in (1, 2, 4)}
    err = lambda a, b: (mx.linalg.norm(a - b) / mx.linalg.norm(b)).item()
    out = {
        "fp32: width against one token": {w: err(ref[w], ref[1]) for w in (2, 4)},
        "checkpoint precision: width against one token": {w: err(low[w], low[1]) for w in (2, 4)},
        "checkpoint precision against fp32 of the same width": {w: err(low[w], ref[w]) for w in low},
        "peak_gb": mx.get_peak_memory() / 1e9,
    }
    print(json.dumps(out, indent=1))
    json.dump(out, open(sys.argv[2], "w"), indent=1)


main()
