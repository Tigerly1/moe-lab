import sys, mlx.core as mx
sys.path.insert(0, sys.argv[1])
import r26_moe as f
bad = dict(rounded=0, few=0, allequal=0); wb = 0
for s in range(300):
    k = mx.random.key(s)
    for name, l in dict(rounded=mx.round(4 * mx.random.normal((1, 1, 256), key=k)) / 4, few=mx.random.randint(0, 3, (1, 1, 256), key=k).astype(mx.float32), allequal=mx.zeros((1, 1, 256))).items():
        i = mx.argpartition(-l, 7, axis=-1)[..., :8]
        w = mx.softmax(mx.take_along_axis(l, i, axis=-1), axis=-1)
        a, b = f.route(l, 8)
        bad[name] += (a != i.flatten()).sum().item(); wb += (b != w.flatten()).sum().item()
print("ties: experts that differ from argpartition", bad, "weights", wb, "of", 300 * 8, "each")
