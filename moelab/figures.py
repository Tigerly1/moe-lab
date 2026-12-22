"""Thesis figures from measured data (one command, no GPU):

    .venv/bin/python -m moelab.figures      # -> docs/thesis/fig/*.pdf (+ .png previews)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs/thesis/fig")
R = lambda p: json.load(open(os.path.join(ROOT, "runs", p)))  # noqa: E731
INK, MUTED, ACC, WARM, BAD = "#16202c", "#7a8591", "#1f5fbf", "#c8641c", "#c23b3b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": "#e4e7ea", "grid.linewidth": 0.6, "legend.frameon": False})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=150)
    plt.close(fig)
    print("wrote", name)


def speedup_vs_T():
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for f, lab, col, ls in [("cmp_tiles_v2_qwen3-30b-a3b_trace.json", "tiles_v2 (runda 3), ślady", INK, "-"),
                            ("cmp_metal_q4_tiles_mma_qwen3_trace.json", "kafle + MMA (runda 1), ślady rzeczywiste", ACC, "-"),
                            ("cmp_metal_q4_tiles_mma_qwen3_uniform.json", "kafle + MMA, routing jednostajny", ACC, "--"),
                            ("cmp_metal_q4_tiles_b_qwen3_trace.json", "kafle skalarne, ślady", WARM, "-"),
                            ("cmp_v31_qwen3_trace.json", "v31 (GEMV na slot), ślady", MUTED, ":")]:
        s = R(f)["summary"]
        T = [x["T"] for x in s]; y = [x["speedup_B_over_A"] for x in s]
        lo = [x["ci95"][0] for x in s]; hi = [x["ci95"][1] for x in s]
        ax.plot(T, y, ls, color=col, marker="o", ms=3, label=lab)
        ax.fill_between(T, lo, hi, color=col, alpha=0.15, lw=0)
    ax.axhline(1, color=MUTED, lw=0.8)
    ax.set_xscale("log", base=2); ax.set_xticks(T, [str(t) for t in T]); ax.set_xlabel("tokeny w kroku T"); ax.set_ylabel("przyspieszenie vs mlx-lm (×)")
    ax.set_title("Qwen3-30B-A3B, warstwa MoE, bf16 / int4", fontsize=10, color=INK)
    ax.legend(fontsize=8)
    save(fig, "speedup_vs_T")


def unique_experts(stats="routing_qwen3_stats.json", name="unique_experts"):
    s = R(stats)
    T = s["T"]
    cons = np.mean([v["consecutive"] for v in s["domains"].values()], axis=0)
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(T, [s["k"] * t for t in T], "--", color=BAD, label="sloty T·k (czytane per-slot)")
    ax.plot(T, s["uniform"], ":", color=MUTED, label="model jednostajny")
    ax.plot(T, s["batched"], "-o", ms=3, color=WARM, label="tokeny z różnych sekwencji")
    ax.plot(T, cons, "-o", ms=3, color=ACC, label="kolejne tokeny (ślady)")
    ax.set_xscale("log", base=2); ax.set_xticks(T, [str(t) for t in T]); ax.set_ylim(0, s["E"] * 1.1); ax.set_xlabel("T"); ax.set_ylabel("unikalni eksperci U(T)")
    ax.legend(fontsize=8)
    save(fig, name)


def per_layer():
    d = R("routing_qwen3_perlayer.json")
    ov = np.array(d["adj_overlap"]) * 100
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    ax.bar(range(len(ov)), ov, color=[BAD] + [ACC] * (len(ov) - 1), width=0.8)
    ax.axhline(100 * 8 / 128, color=MUTED, ls="--", lw=1, label="routing losowy (6,25%)")
    ax.set_xlabel("warstwa"); ax.set_ylabel("% ekspertów wspólnych\nz poprzednim tokenem"); ax.legend(fontsize=8)
    save(fig, "per_layer_overlap")


def sustained():
    d = R("sustained_T1.json")["rows"]
    t = np.array([x["t_s"] for x in d]); r = np.array([x["ratio"] for x in d])
    k = 200; rm = np.convolve(r, np.ones(k) / k, mode="valid")
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    ax.plot(t, r, ",", color=MUTED, alpha=0.3)
    ax.plot(t[k - 1:], rm, color=ACC, lw=1.5, label="średnia krocząca (200 rund)")
    ax.set_ylim(1.0, 1.35); ax.set_xlabel("sekundy ciągłego obciążenia"); ax.set_ylabel("przyspieszenie (×)")
    ax.legend(fontsize=8)
    save(fig, "sustained_ratio")


def verify_bench():
    d = R("e2e_verify_bench_v2.json")
    c = [x["chunk"] for x in d]; s = [np.median(x["stock"]) for x in d]; v = [np.median(x["variant"]) for x in d]
    x = np.arange(len(c)); w = 0.38
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.bar(x - w / 2, s, w, color=MUTED, label="mlx-lm")
    ax.bar(x + w / 2, v, w, color=ACC, label="nasz kernel")
    for i in range(len(c)):
        ax.text(x[i] + w / 2, v[i] + 3, f"+{100 * (v[i] / s[i] - 1):.0f}%", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [str(k) for k in c]); ax.set_xlabel("tokenów na krok weryfikacji"); ax.set_ylabel("tokeny/s (cały model)")
    ax.legend(fontsize=8)
    save(fig, "verify_bench")


def ablation():
    pairs = [("Qwen3 (K=768)", "cmp_v31_qwen3-30b-a3b.json", "cmp_v31_abl-qwen3-f1024.json"),
             ("gpt-oss (K=2880)", "cmp_v31_gpt-oss-20b.json", "cmp_v31_abl-gptoss-3072.json")]
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    for i, (lab, a, b) in enumerate(pairs):
        ua = R(a)["summary"][0]["speedup_B_over_A"]; al = R(b)["summary"][0]["speedup_B_over_A"]
        ax.barh(i, (al - 1) * 100, color=ACC); ax.barh(i, (ua - al) * 100, left=(al - 1) * 100, color=WARM)
    ax.set_yticks(range(len(pairs)), [p[0] for p in pairs])
    ax.set_xlabel("przyspieszenie przy T=1 (%)")
    ax.legend(["fuzja + mniej dispatchy", "wolna ścieżka MLX (K % 512 ≠ 0)"], fontsize=8, loc="lower right")
    save(fig, "ablation_alignment")


def mxfp4():
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for f, lab, col in [("cmp_mxfp4_r5_qwen3_trace.json", "Qwen3-30B-A3B, ślady", ACC),
                        ("cmp_mxfp4_r5_gpt-oss-20b.json", "gpt-oss-20b, jednostajny", WARM)]:
        s = R(f)["summary"]
        T = [x["T"] for x in s]; y = [x["speedup_B_over_A"] for x in s]
        ax.plot(T, y, "-o", ms=3, color=col, label=lab)
        ax.fill_between(T, [x["ci95"][0] for x in s], [x["ci95"][1] for x in s], color=col, alpha=0.15, lw=0)
    ax.axhline(1, color=MUTED, lw=0.8)
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    ax.set_xlabel("tokeny w kroku T"); ax.set_ylabel("przyspieszenie vs mlx-lm MXFP4 (×)"); ax.legend(fontsize=8)
    save(fig, "mxfp4_speedup")


def roofline_measured():
    """Measured points on the M4 Pro roofline (Qwen3 shape, int4 g64, uniform routing).
    Bytes use the uniform-routing U(T); peaks are measured: ~250 GB/s read, ~6.2 TFLOPS simdgroup MMA."""
    from . import roofline as rl
    from .shapes import SHAPES
    sh = SHAPES["qwen3-30b-a3b"]
    BW, P = 250e9, 6.2e12
    pts = {"mlx-lm": [], "nasz kernel": []}
    for x in R("crossover_r6_q4_qwen3_uniform.json")["summary"]:
        T = x["T"]; fl = rl.flops(T, sh.d, sh.f, sh.k); by = rl.bytes_moved(T, sh.d, sh.f, sh.E, sh.k, 4.5)
        pts["mlx-lm"].append((fl / by, fl / (x["A_us"] * 1e-6) / 1e12, T))
        pts["nasz kernel"].append((fl / by, fl / (x["B_us"] * 1e-6) / 1e12, T))
    ai = np.logspace(-0.5, 3, 200)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(ai, np.minimum(ai * BW, P) / 1e12, color=INK, lw=1.2, label="dach: 250 GB/s, 6,2 TFLOPS")
    for (lab, v), col in zip(pts.items(), (MUTED, ACC)):
        ax.plot([p[0] for p in v], [p[1] for p in v], "o-", ms=4, color=col, label=lab)
    for a_, y, T in pts["nasz kernel"]:
        ax.annotate(f"T={T}", (a_, y), textcoords="offset points", xytext=(4, -10), fontsize=7, color=MUTED)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("intensywność arytmetyczna (FLOP/B)")
    ax.set_ylabel("TFLOP/s"); ax.set_title("Qwen3-30B-A3B, int4, routing jednostajny, M4 Pro", fontsize=10, color=INK)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "roofline_measured")


MODELS = [("Q", "Qwen3-30B-A3B", "Qwen3-30B-A3B-4bit", INK), ("G", "gpt-oss-20b", "gpt-oss-20b-MXFP4-Q8", ACC),
          ("D", "DeepSeek-V2-Lite", "DeepSeek-V2-Lite-Chat-4bit-mlx", WARM)]


def batch_scaling():
    """Round 8: aggregate throughput vs concurrent requests (BatchGenerator, latest mlx-lm), stock vs ours."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
    for key, lab, _, col in MODELS:
        rows = R(f"r8/latest/{key}_batch_fused.json")["rows"]
        B = [r["B"] for r in rows]
        axes[0].plot(B, [r["stock_tps"] for r in rows], "--", color=col, marker="o", ms=3)
        axes[0].plot(B, [r["variant_tps"] for r in rows], "-", color=col, marker="o", ms=3, label=lab)
        axes[1].plot(B, [r["speedup"] for r in rows], "-", color=col, marker="o", ms=3, label=lab)
    for ax in axes:
        ax.set_xscale("log", base=2); ax.set_xticks(B, [str(b) for b in B]); ax.set_xlabel("równoległe zapytania B")
    axes[0].set_ylabel("łączna przepustowość (tok/s)"); axes[0].set_title("linia ciągła: nasze, przerywana: mlx-lm", fontsize=9, color=MUTED)
    axes[1].axhline(1, color=MUTED, lw=0.8); axes[1].set_ylabel("przyspieszenie (×)"); axes[1].legend(fontsize=8)
    save(fig, "batch_scaling")


def server_and_llamacpp():
    """Round 8: real mlx_lm.server A/B and llama.cpp, 32 / 8 / 1 concurrent clients."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
    w = 0.38
    for i, (key, lab, name, col) in enumerate(MODELS):
        sm = {x["clients"]: x for x in R(f"r8/server_{name}.json")["summary"]}
        axes[0].bar(i - w / 2, sm[32]["stock_tps"], w, color=MUTED)
        axes[0].bar(i + w / 2, sm[32]["ours_tps"], w, color=col)
        axes[0].text(i + w / 2, sm[32]["ours_tps"] + 4, f"{sm[32]['speedup']:.2f}×", ha="center", fontsize=8, color=INK)
    axes[0].set_xticks(range(3), [m[1] for m in MODELS], fontsize=8); axes[0].set_ylabel("tok/s, 32 klientów HTTP")
    axes[0].set_title("mlx_lm.server: szary = stock, kolor = nasze", fontsize=9, color=MUTED)
    lc = {x["clients"]: x for x in R("r8/server_llamacpp_vs_ours_qwen3.json")["summary"]}
    st = {x["clients"]: x for x in R("r8/server_Qwen3-30B-A3B-4bit.json")["summary"]}
    C = [1, 8, 32]
    axes[1].plot(C, [lc[c]["stock_tps"] for c in C], "-", color=WARM, marker="s", ms=4, label="llama.cpp (Q4_0)")
    axes[1].plot(C, [st[c]["stock_tps"] for c in C], "--", color=MUTED, marker="o", ms=4, label="mlx-lm stock")
    axes[1].plot(C, [lc[c]["ours_tps"] for c in C], "-", color=INK, marker="o", ms=4, label="mlx-lm + nasze kernele")
    axes[1].set_xscale("log", base=2); axes[1].set_xticks(C, [str(c) for c in C]); axes[1].set_xlabel("równoległe zapytania HTTP")
    axes[1].set_ylabel("łączna przepustowość (tok/s)"); axes[1].set_title("Qwen3-30B-A3B, serwer", fontsize=9, color=MUTED)
    axes[1].legend(fontsize=8)
    save(fig, "server_llamacpp")


def load_policy():
    """Round 7: speedup vs load T*k/E with the custom kernels forced (grids), threshold lines of the dispatchers."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), sharey=True)
    for ax, files, title in [(axes[0], ["grid_q4.json", "grid_small_q4.json"], "int4"), (axes[1], ["grid_mxfp4.json", "grid_small_mxfp4.json"], "MXFP4")]:
        for f in files:
            rows = R(f)["rows"]
            for shape in dict.fromkeys(r["shape"] for r in rows):
                rr = [r for r in rows if r["shape"] == shape]
                small = "small" in f
                ax.plot([r["load"] for r in rr], [r["speedup"] for r in rr], "-" if not small else ":", marker="o", ms=2.5,
                        color=(BAD if "gpt-oss" in shape and title == "int4" else (MUTED if small else ACC)), lw=1, alpha=0.8)
        ax.axhline(1, color=INK, lw=0.8)
        ax.axvline(24, color=ACC, lw=0.8, ls="--"); ax.axvline(8, color=MUTED, lw=0.8, ls="--")
        ax.set_xscale("log", base=2); ax.set_xlabel("obciążenie L = T·k/E (tokeny na eksperta)"); ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("przyspieszenie kernela vs mlx-lm (×)")
    axes[0].text(1.1, 0.5, "czerwony: int4 przy d = 2880\nszary: małe eksperty\nprzerywane: progi dyspozytora", fontsize=7, color=MUTED)
    save(fig, "load_policy")


def neuron_skip_quality():
    """Quality cost against bytes saved: one threshold (round 21) and two (round 22), two held-out text sets."""
    def pts(name):
        for r in R(name)["results"][1:]:
            if r.get("kept_o", 1.0) < 1 or "mean" in r["variant"]:
                continue
            up, dn = (r["kept_n"],) * 2 if "kept_n" in r else (r["up_read"], r["down_read"])
            yield "d" in r["variant"], 100 * ((1 - up) + (1 - dn) * 8 / 9) * 7.08 / 31.86, r["kl"]

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, title, files in ((axs[0], "teksty testowe, zestaw 1", ["r21/threshold_quality_1.json", "r22/quality_1.json", "r22/quality_2.json"]),
                             (axs[1], "teksty testowe, zestaw 2", ["r21/threshold_quality_2.json", "r22/quality_3_set2.json"])):
        p = [q for f in files for q in pts(f)]
        for two, lab, col, mark in ((False, "jeden próg (bramka)", MUTED, "o"), (True, "dwa progi (bramka, potem h)", ACC, "s")):
            ax.plot(*zip(*[(x, y) for t, x, y in p if t == two]), ls="", marker=mark, ms=6, color=col, label=lab)
        ax.axhline(0.0045, color=WARM, lw=1, ls="--", label="szum zaokrągleń bf16")
        ax.set_title(title, fontsize=10, color=INK); ax.set_xlabel("mniej bajtów wag na warstwę (%)"); ax.set_ylim(0, 0.13); ax.set_xlim(8, 32)
    axs[0].set_ylabel("KL względem pełnego modelu"); axs[0].legend(fontsize=8, loc="upper left")
    save(fig, "neuron_skip_quality")


def single_chat_stack():
    """ms per token of the stacked single-chat changes on the 2.5 GB stand-in, two launches."""
    a, b = R("r22/e2e_1.json")["arms"], R("r22/e2e_2.json")["arms"]
    rows = [("stock", "mlx-lm main", MUTED), ("2053", "#2053", INK), ("exact stack", "#2053 + router + limit bufora", INK),
            ("n.6 d.4", "pomijanie neuronów 60/40", ACC), ("n.6 d.4 +router", "  + router", ACC),
            ("n.6 d.4 +router +limit", "  + limit bufora", ACC), ("n.6 d.4 +router +limit +head", "  + skrót lm_head", ACC)]
    ms = [(a[k]["ms"] + b[k]["ms"]) / 2 for k, _, _ in rows]
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    ax.barh(range(len(rows)), ms, color=[c for _, _, c in rows], height=0.62)
    for i, v in enumerate(ms):
        ax.text(v + 0.1, i, f"{v:.2f} ms  ({ms[0] / v:.2f}×)".replace(".", ","), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True); ax.set_xlim(0, 14.5); ax.set_xlabel("czas na token (ms), jedna rozmowa")
    ax.set_title("szary: baza, czarny: wynik dokładny, niebieski: przybliżony", fontsize=9, color=INK)
    save(fig, "single_chat_stack")


def qwen4_exact_ladder():
    """ms per token on the Qwen4 stand-in, every step bit-identical to mlx-lm, two launches."""
    a, b = [{k: float(np.median(v)) for k, v in R(f"r26/ladder_{n}.json")["ms"].items()} for n in (1, 2)]
    rows = [("stock", "mlx-lm main"), ("compiled", "+ warstwy śledzone raz"), ("hyper", "+ hyper-connections"),
            ("fused", "+ blok MoE"), ("all", "+ atencja liniowa"), ("all +gate32", "+ router w fp32 raz")]
    ms = [(a[k] + b[k]) / 2 for k, _ in rows]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    ax.barh(range(len(rows)), ms, color=[MUTED] + [ACC] * 5, height=0.62)
    for i, (k, _) in enumerate(rows):
        ax.plot([a[k], b[k]], [i, i], color=INK, lw=1.4)
        ax.text(max(a[k], b[k]) + 0.15, i, f"{ms[i]:.1f} ms  ({ms[0] / ms[i]:.2f}×)".replace(".", ","), va="center", fontsize=8.5, color=INK)
    ax.axvline(8.2, color=WARM, lw=1, ls="--")
    ax.text(8.1, -0.72, "samo czytanie wag (szacunek)", fontsize=8, color=WARM, ha="right")
    ax.set_yticks(range(len(rows)), [r[1] for r in rows]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True); ax.set_xlim(0, 19.5); ax.set_xlabel("czas na token (ms), jedna rozmowa, zastępnik Qwen4-35B-A3B")
    save(fig, "qwen4_exact_ladder")


def qwen4_full_model():
    """Full Qwen4-35B-A3B: tokens per second, stock against the bit-identical kernels, mean of two launches."""
    runs = [R(f"r27/time_{n}.json") for n in (1, 2)]
    arms = [("stock", "mlx-lm", MUTED), ("kernels +gate32", "nasze kernele, te same bity", ACC)]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    for j, (arm, label, color) in enumerate(arms):
        ms = [np.mean([np.median(r[c][arm]) for r in runs]) for c in ("english", "long")]
        x = np.arange(2) + (j - 0.5) * 0.34
        ax.bar(x, [1e3 / m for m in ms], width=0.32, color=color, label=label)
        for xi, m in zip(x, ms):
            ax.text(xi, 1e3 / m + 1, f"{1e3 / m:.0f}", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks([0, 1], ["krótki kontekst (46)", "długi kontekst (4033)"]); ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True); ax.set_ylim(0, 108); ax.set_ylabel("tokeny na sekundę"); ax.legend(loc="upper right", fontsize=8.5, ncol=2)
    save(fig, "qwen4_full_model")


def byte_wall():
    """Full Qwen4 and Qwen3.6, short context: ms per token split into the reading of the weights and everything else."""
    med = lambda f, c, a: np.median(R(f)[c][a]) if "r27" in f else np.median(R(f)[c]["ms"][a])
    q4 = [np.mean([med(f"r27/time_{n}.json", "english", a) for n in (1, 2)]) for a in ("stock", "kernels +gate32")]
    q36 = [np.mean([med(f"r34/full_{n}.json", "46", a) for n in (1, 2)]) for a in ("stock", "late state")]
    rows = [("Qwen4, mlx-lm", q4[0], 8.89), ("Qwen4, nasze kernele", q4[1], 8.89), ("Qwen3.6, mlx-lm", q36[0], 7.87), ("Qwen3.6, nasze kernele", q36[1], 7.87)]
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    for y, (_, ms, floor) in zip((3.3, 2.5, 1.0, 0.2), rows):
        ax.barh(y, floor, height=0.62, color=MUTED, label="samo czytanie wag i stanu (228 GB/s)" if y > 3 else None)
        ax.barh(y, ms - floor - 0.05, left=floor + 0.05, height=0.62, color=ACC, label="reszta: to można skrócić" if y > 3 else None)
        ax.text(ms + 0.15, y, f"{ms:.1f} ms".replace(".", ","), va="center", fontsize=9.5, color=INK)
    ax.set_yticks([3.3, 2.5, 1.0, 0.2], [r[0] for r in rows]); ax.grid(axis="y", visible=False); ax.set_axisbelow(True)
    ax.set_xlim(0, 19); ax.set_xlabel("ms na token"); ax.legend(loc="upper center", bbox_to_anchor=(0.42, 1.2), fontsize=8.5, ncol=2, frameon=False)
    save(fig, "byte_wall")


if __name__ == "__main__":
    for f in (speedup_vs_T, unique_experts, per_layer, sustained, verify_bench, ablation, mxfp4, roofline_measured,
              batch_scaling, server_and_llamacpp, load_policy, neuron_skip_quality, single_chat_stack, qwen4_exact_ladder, qwen4_full_model, byte_wall):
        f()
    unique_experts("routing_gptoss_stats.json", "unique_experts_gptoss")
