"""Round 35: the row numbers of the n-gram lookup kernel at the real table sizes (10 million rows), without the tables.

The kernel of r29_ngram.py is cut after the hash and gives out the row; mlx-lm's NGramEmbedding gives out its row in place
of the table's content. Tokens: a real text, random ids, and ends of text in every position. ram.py 1 r35_lookup.py <model folder>"""

import json
import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent))
import r29_ngram as g
from mlx_lm.models.qwen4_exp import config, layers
from r27_full_qwen4 import ROOT, load_tokenizer

path = Path(sys.argv[1])
cfg = json.loads((path / "config.json").read_text())["text_config"]
e = layers.NGramEmbedding(config.TextArgs.from_dict(cfg), ple_layer_index=0)
e.ngram_embedding = [lambda rows: rows[..., None]] * 16
cut = g._LOOKUP.index("    const device uint32_t* w;")


def kernel(source, name):
    return mx.fast.metal_kernel(name=name, input_names=["ids", "prev", "hash"], output_names=["out"], source=source + "    out[head] = int64_t(row);\n")


def rows(k, ids, prev):
    return mx.concatenate([k(inputs=[ids, prev, g._const(e, i)], template=[("TRIGRAM", i == 1)], grid=(8, 1, 1), threadgroup=(1, 1, 1),
                             output_shapes=[(1, 1, 8)], output_dtypes=[mx.int64])[0] for i in range(2)], axis=-1)


eos, V = e.eos_token_id, cfg["vocab_size"]
text = load_tokenizer(path).encode((ROOT / "docs/RESEARCH.md").read_text())[:1000]
rand = mx.random.randint(0, V, (1000,), key=mx.random.key(0)).tolist()
tokens = text + [eos if i % 7 in (2, 5, 6) else t for i, t in enumerate(rand)] + [0, V - 1, V - 1, V - 1, eos, eos, eos, 0]


def differ(k):
    bad, prev = [], mx.array([[eos, eos]]) ^ eos
    for t in tokens:
        ids, cache = mx.array([[t]]), type("C", (list,), {"lengths": None})([None, None, None, prev])
        bad.append((rows(k, ids, prev) != e(ids, cache)).sum())
        prev = cache[3]
    return mx.stack(bad).sum().item()


src = g._LOOKUP[:cut]
print(f"tables of {min(e.head_vocab_sizes)} to {max(e.head_vocab_sizes)} rows, {len(tokens)} tokens x 16 heads: {differ(kernel(src, 'rows_ok'))} rows differ")
for i, (what, old, new) in enumerate([("older token after an end of text", "t1 == eos ? eos : ", ""), ("tokens swapped", "prev[1]", "prev[0]"), ("32-bit hash", "int64_t mixed = (t0", "int64_t mixed = int(t0")]):
    assert src.count(old) == 1, what
    print(f"broken: {what}: {differ(kernel(src.replace(old, new), f'rows_bad_{i}'))} rows differ")
