"""Draw the report figures from part2/results (run from part2/)."""
import json, re, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results"
def read(f):
    t = open(os.path.join(R, f)).read()
    return float(re.search(r"ppl: ([\d.]+)", t).group(1)), float(re.search(r"comp_rate: ([\d.]+)%", t).group(1))

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#b4b2aa"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
os.makedirs("figures", exist_ok=True)
base = read("base.txt")[0]

# Figure 1: sensitivity screening
sens = json.load(open(os.path.join(R, "sens_rtn_w3g128.json")))
proj = ["q_proj", "v_proj", "o_proj", "k_proj", "up_proj", "down_proj", "gate_proj"]
vals = [sens[p] for p in proj]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
xmax = 20
ax.barh(proj, [min(v, xmax) for v in vals], color=BLUE, height=0.6)
ax.axvline(sens["fp16"], color=INK2, lw=1, ls="--")
ax.text(sens["fp16"], -0.75, f" fp16 {sens['fp16']:.2f}", color=INK2, va="center", fontsize=9)
for i, v in enumerate(vals):
    ax.text(min(v, xmax) + 0.15, i, f"{v:.2f}" + ("  (axis cut)" if v > xmax else ""), va="center", color=INK, fontsize=9)
ax.set_ylim(-1.1, len(proj) - 0.4); ax.set_xlim(11, xmax + 2.5); ax.set_xlabel("validation PPL (40 segments)")
ax.set_title("3-bit RTN on one projection type, rest fp16", color=INK, loc="left", fontsize=11)
ax.grid(axis="x", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("figures/fig1_sensitivity.png", dpi=200); plt.close(fig)

# Figure 2: Case 2 experiments
runs = [("A", "per-channel\nsym", "case2_A.txt"), ("C", "A +\ngate g128", "case2_C.txt"),
        ("D", "per-channel\nasym + clip", "case2_D.txt"), ("F", "D + act-order\ngate g256", "case2_F.txt"),
        ("H", "prune 6.6%\ng128 asym", "case2_H.txt"), ("G", "g128 asym\nq/v 2-bit", "case2_G.txt")]
res = [read(f) for _, _, f in runs]
fig, ax = plt.subplots(figsize=(7.0, 3.8))
labels = [f"{k}\n{d}" for k, d, _ in runs]
colors = [BLUE if k == "G" else GRAY for k, _, _ in runs]
ax.bar(range(len(runs)), [p for p, _ in res], color=colors, width=0.6)
ax.axhline(20, color=INK2, lw=1, ls="--"); ax.text(len(runs) - 0.5, 20.3, "limit 20", ha="right", color=INK2, fontsize=9)
ax.axhline(base, color=INK2, lw=0.8, ls=":"); ax.text(-0.45, base - 1.3, f"fp16 {base:.2f}", ha="left", color=INK2, fontsize=9)
for i, (p, r) in enumerate(res):
    ax.text(i, p + 0.4, f"{p:.2f}\n{r:.2f}%", ha="center", color=INK, fontsize=8)
ax.set_xticks(range(len(runs))); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylim(0, 33); ax.set_ylabel("WikiText-2 PPL")
ax.set_title("Case 2 experiments (all >= 81% compression); G is the final choice", color=INK, loc="left", fontsize=11)
ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("figures/fig2_case2.png", dpi=200); plt.close(fig)

# Figure 3: compression vs PPL for every full run
groups = {
    "quantization only": (BLUE, [("C1 RTN 4b", "case1_rtn_w4g128.txt"), ("C1 GPTQ 4b", "case1_gptq_w4g128.txt"),
                                 ("Case 1", "case1_gptq_qo3.txt"), ("C2-A", "case2_A.txt"), ("C2-C", "case2_C.txt"),
                                 ("C2-D", "case2_D.txt"), ("C2-F", "case2_F.txt"), ("Case 2 (G)", "case2_G.txt")]),
    "SVD + quantization": (ORANGE, [("Case 3", "case3_S1.txt")]),
    "pruning + quantization": (AQUA, [("C2-H", "case2_H.txt"), ("Case 4", "case4_v1.txt")]),
}
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.scatter([0], [base], s=40, color=INK2, zorder=3); ax.annotate("fp16", (0, base), textcoords="offset points", xytext=(6, -12), fontsize=8, color=INK2)
for g, (c, items) in groups.items():
    pts = [read(f) for _, f in items]
    ax.scatter([r for _, r in pts], [p for p, _ in pts], s=46, color=c, label=g, edgecolor=SURF, linewidth=1.5, zorder=3)
    for (name, _), (p, r) in zip(items, pts):
        off = {"Case 1": (2, -15), "Case 2 (G)": (8, -12), "C1 RTN 4b": (-60, 4), "C2-H": (8, 2)}.get(name, (6, 4))
        if name.startswith("Case") or name in ("C1 RTN 4b", "C2-A", "C2-H"):
            ax.annotate(name, (r, p), textcoords="offset points", xytext=off, fontsize=8, color=INK)
ax.set_xlabel("compression ratio of target Linear layers (%)"); ax.set_ylabel("WikiText-2 PPL")
ax.set_xlim(-3, 92); ax.set_ylim(10, 40)
ax.legend(frameon=False, loc="upper left", fontsize=8.5)
ax.set_title("Compression ratio vs. PPL of every full evaluation", color=INK, loc="left", fontsize=11)
ax.grid(color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("figures/fig3_tradeoff.png", dpi=200); plt.close(fig)
print("figures written")
