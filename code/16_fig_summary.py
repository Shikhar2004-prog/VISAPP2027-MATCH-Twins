"""Summary figure (paper/figs/summary.pdf):
(a) accuracy vs grounded share across all pretrained models (POPE and GQA) -> they are anti-correlated;
(b) training objectives on GQA-Evidence: naive ECA (hollow) -> twin-corrected ECA (filled) vs accuracy.
All numbers from results/analysis/eca.json."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from common import *

E = json.load(open(f"{RES}/analysis/eca.json"))
C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", violet="#6250d6", red="#e34948", green="#1f8a4c",
         ink="#0b0b0b", ink2="#52514e", grid="#e6e5e0", gray="#a3a198")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 7.5,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": C["ink2"],
                     "axes.linewidth": 0.6})
NAMES = {"smolvlm256m": "SmolVLM-256M", "smolvlm500m": "SmolVLM-500M", "smolvlm2b": "SmolVLM2-2B", "qwen2vl2b": "Qwen2-VL-2B",
         "internvl3_2b": "InternVL3-2B", "qwen25vl3b": "Qwen2.5-VL-3B", "qwen3vl4b": "Qwen3-VL-4B", "qwen25vl7b": "Qwen2.5-VL-7B",
         "llavaov7b": "LLaVA-OV-7B", "internvl3_8b": "InternVL3-8B", "qwen3vl8b": "Qwen3-VL-8B"}
SMOL = {"smolvlm256m", "smolvlm500m", "smolvlm2b"}

fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.45), gridspec_kw=dict(width_ratios=[1, 1.08]))

# ---------------- (a) accuracy vs grounded share
ax = axes[0]
for ds, col, mk, lab in [("pope_eval", C["blue"], "o", "POPE"), ("gqa_eval", C["orange"], "s", "GQA")]:
    ms = [m for m in NAMES if f"{m}|{ds}|nec" in E]
    acc = np.array([E[f"{m}|{ds}|nec"]["acc"][0] for m in ms]); sh = np.array([E[f"{m}|{ds}|nec"]["eca_share"] for m in ms]) * 100
    big = np.array([m not in SMOL for m in ms])
    if ds == "pope_eval":
        rho, p = spearmanr(acc, sh); sub = "11 models"
    else:
        rho, p = spearmanr(acc[big], sh[big]); sub = "8 models $\\geq$2B"
    ax.scatter(acc[big], sh[big], s=26, marker=mk, color=col, edgecolor="white", lw=0.6, zorder=3,
               label=f"{lab}: $\\rho$={rho:.2f} (p={p:.3f}, {sub})")
    ax.scatter(acc[~big], sh[~big], s=22, marker=mk, facecolor="white", edgecolor=col, lw=0.9, zorder=3)
    xs = acc[big]; b = np.polyfit(xs, sh[big], 1); xx = np.linspace(xs.min() - .01, xs.max() + .01, 10)
    ax.plot(xx, np.polyval(b, xx), color=col, lw=1.0, ls="--", alpha=0.8, zorder=2)
    for m, a, s in zip(ms, acc, sh):
        if m == "internvl3_8b":
            ax.annotate("InternVL3-8B", (a, s), xytext=(-46, -14) if ds == "pope_eval" else (9, 7), textcoords="offset points",
                        fontsize=6.6, color=col, arrowprops=dict(arrowstyle="-", color=col, lw=0.6))
        if m == "qwen25vl7b" and ds == "pope_eval":
            ax.annotate("Qwen2.5-VL-7B", (a, s), xytext=(-62, 6), textcoords="offset points", fontsize=6.6, color=col,
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.6))
ax.set_xlabel("accuracy (evidence-necessary items)")
ax.set_ylabel("grounded share of correct answers (%)")
ax.set_title("(a) more accurate models are less grounded", fontsize=8, loc="left", fontweight="bold")
ax.grid(color=C["grid"], lw=0.5); ax.set_axisbelow(True)
ax.scatter([], [], s=22, facecolor="white", edgecolor=C["ink2"], lw=0.9, label="hollow: SmolVLM family (not in GQA $\\rho$)")
ax.legend(fontsize=6.2, loc="center left", bbox_to_anchor=(0.0, 0.47), frameon=False, handletextpad=0.3)
ax.set_xlim(0.30, 1.0); ax.set_ylim(26, 66)

# ---------------- (b) training objectives: naive -> twin ECA
ax = axes[1]
TR = [("qwen25vl3b", "base", C["ink2"]), ("qwen25vl3b+sft", "SFT", C["gray"]), ("qwen25vl3b+maskaug", "Mask-Aug", C["gray"]),
      ("qwen25vl3b+cfunk", "CF-Unknown", C["orange"]), ("qwen25vl3b+naive", "naive margin", C["red"]),
      ("qwen25vl3b+match_nt", "MATCH w/o twin", C["violet"]), ("qwen25vl3b+match_m2d1t1", "MATCH (ours)", C["blue"])]
off = {"base": (6, -3), "SFT": (6, -2), "Mask-Aug": (-10, -10), "CF-Unknown": (5, 3), "naive margin": (5, 2),
       "MATCH w/o twin": (-60, 4), "MATCH (ours)": (6, -2)}
for key, lab, col in TR:
    e = E.get(f"{key}|gqa_eval|nec")
    if not e:
        continue
    a, nv, tw = e["acc"][0], e["naive_eca"][0], e["eca"][0]
    if nv - tw > 0.02:
        ax.annotate("", xy=(a, tw), xytext=(a, nv), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, mutation_scale=7))
        ax.scatter([a], [nv], s=22, facecolor="white", edgecolor=col, lw=1.0, zorder=3)
    ax.scatter([a], [tw], s=60 if "ours" in lab else 26, marker="*" if "ours" in lab else "o", color=col,
               edgecolor="white", lw=0.5, zorder=4)
    dx, dy = off[lab]
    ax.annotate(lab, (a, tw), xytext=(dx, dy), textcoords="offset points", fontsize=6.6, color=col,
                fontweight="bold" if "ours" in lab else "normal")
ax.set_xlabel("accuracy on GQA-Evidence")
ax.set_ylabel("evidence-contingent accuracy")
ax.set_xlim(0.595, 0.69); ax.set_ylim(-0.03, 0.70)
ax.set_title("(b) naive grounding (hollow) $\\rightarrow$ twin-corrected (filled)", fontsize=8, loc="left", fontweight="bold")
ax.grid(color=C["grid"], lw=0.5); ax.set_axisbelow(True)
fig.tight_layout(w_pad=1.6)
fig.savefig(f"{ROOT}/paper/figs/summary.pdf", bbox_inches="tight")
fig.savefig(f"{ROOT}/paper/figs/summary.png", bbox_inches="tight", dpi=200)
print("ok")
