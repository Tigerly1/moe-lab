"""Round 34: the late state against mlx-lm, layer by layer: every output, both states after a flush at any moment, large
and small inputs; and broken copies that must fail. Real weights of layers 0 to 7. Arguments of r31_time.py."""

import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).parent))
import r34_late_state as o
from r31_time import load

m, _ = load(Path(sys.argv[1]))
nets = [l.linear_attn for l in m.layers[:8] if l.is_linear]
t, STEPS = mx.bfloat16, 24


class Cache(list):
    lengths = None

    def advance(self, n):
        pass


def differ(a, b):
    assert a.dtype == b.dtype and a.size == b.size
    v = {2: mx.uint16, 4: mx.uint32}[a.itemsize]
    return (a.reshape(-1).view(v) != b.reshape(-1).view(v)).sum().item()


def start(i):
    return mx.random.normal((1, 3, 8192), key=mx.random.key(i)).astype(t), mx.random.normal((1, 32, 128, 128), key=mx.random.key(50 + i)) * 0.1


xs = [[(mx.random.normal((1, 1, 2048), key=mx.random.key(1000 * i + s)) * (0.1, 1.0, 4.0)[(i + s) % 3]).astype(t) for s in range(STEPS)] for i in range(len(nets))]
want = []
for i, n in enumerate(nets):
    c, seen = Cache(start(i)), []
    for x in xs[i]:
        seen.append((n(x, None, c), c[0], c[1]))
    mx.eval(seen)
    want.append(seen)


def test():
    out = state = 0
    for i, n in enumerate(nets):
        c = Cache(start(i))
        c.late = []
        for s, x in enumerate(xs[i]):
            write = len(c.late) == 3 * (o.EVERY - 1)
            y, c[0], new = o.delta(n, x, c[0], c[1], c.late, write)
            if write:
                c[1], c.late = new[0], []
            else:
                c.late = c.late + new
            seen = Cache(c)  # as if other code read the cache now
            seen.late = list(c.late)
            o.flush([seen])
            out += differ(y, want[i][s][0]) + differ(c[0], want[i][s][1])
            state += differ(seen[1], want[i][s][2])
            mx.eval(c[0], c[1], c.late)
    return {"outputs": out, "states": state}


r = test()
print(f"values that differ: {r}   ({len(nets)} layers x {STEPS} tokens, the state compared after every token)", flush=True)
assert not any(r.values())
names, missed = o._in, 0
fma = "state[i] = fma(static_cast<float>(kj[i]), dj, state[i] * gj);"
MUTANTS = [("replay: two roundings instead of one", fma, "{ float a = state[i] * gj; float b = static_cast<float>(kj[i]) * dj; state[i] = as_type<float>(as_type<uint>(a)) + as_type<float>(as_type<uint>(b)); }"),
           ("replay: decay after the update", fma, "state[i] = fma(static_cast<float>(kj[i]), dj, state[i]) * gj;"),
           ("replay: decay of the next head", "gj = g{j}[hv]", "gj = g{j}[(hv + 1) % HV]"),
           ("the newest update forgotten", None, None)]
for i, (what, old, new) in enumerate(MUTANTS):
    good = o.STAY[:], o.WRITE[:], o.FLUSH[:]
    for n in range(1, o.EVERY):
        body = o._replay(n)
        bad = o._replay(n - 1) if old is None else body
        for j in range(n) if old else ():
            a, b = old.replace("{j}", str(j)), new.replace("{j}", str(j))
            assert a in bad or "{j}" not in old
            bad = bad.replace(a, b)
        assert bad != body
        o.STAY[n] = o.k._kernel(f"r34_m{i}_stay_{n}", names + o._late(n), ["y", "k_out", "d_out", "g_out"], o.k.STEP_SRC.replace(o._load, bad).replace(o._store, "").replace(o._delta, o._give), o.gd._HEADER)
        o.WRITE[n] = o.k._kernel(f"r34_m{i}_write_{n}", names + o._late(n), ["y", "state_out"], o.k.STEP_SRC.replace(o._load, bad), o.gd._HEADER)
    r = test()
    o.STAY, o.WRITE, o.FLUSH = good
    missed += not any(r.values())
    print(f"broken: {what:40s}{r}{'' if any(r.values()) else '   NOT CAUGHT'}", flush=True)
print(f"not caught: {missed} of {len(MUTANTS)}")
