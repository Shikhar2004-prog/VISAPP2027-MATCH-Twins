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

fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.35), gridspec_kw=dict(width_ratios=[1, 1.05]))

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
        if m == "internvl3_8b" and ds == "pope_eval":
            ax.annotate("InternVL3-8B", (a, s), xytext=(-6, 0), textcoords="offset points", fontsize=6.4, color=col, ha="right", va="center")
        if m == "internvl3_8b" and ds == "gqa_eval":
            ax.annotate("InternVL3-8B", (a, s), xytext=(0, -11), textcoords="offset points", fontsize=6.4, color=col, ha="center")
        if m == "qwen25vl7b" and ds == "pope_eval":
            ax.annotate("Qwen2.5-VL-7B", (a, s), xytext=(4, 6), textcoords="offset points", fontsize=6.4, color=col,
                        ha="left", va="bottom")
ax.set_xlabel("accuracy (evidence-necessary items)")
ax.set_ylabel("grounded share of correct answers (%)")
ax.set_title("(a) more accurate models are less grounded", fontsize=8, loc="left", fontweight="bold")
ax.grid(color=C["grid"], lw=0.5); ax.set_axisbelow(True)
ax.scatter([], [], s=22, facecolor="white", edgecolor=C["ink2"], lw=0.9, label="hollow: SmolVLM family (not in GQA $\\rho$)")
ax.legend(fontsize=6.2, loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25)
ax.set_xlim(0.30, 1.0); ax.set_ylim(24, 80); ax.set_yticks([30, 40, 50, 60])

# ---------------- (b) training objectives: dumbbell naive -> twin ECA (one row per objective)
ax = axes[1]
TR = [("qwen25vl3b", "base (no fine-tuning)", C["ink2"]), ("qwen25vl3b+sft", "SFT", C["gray"]),
      ("qwen25vl3b+maskaug", "Mask-Aug", C["gray"]), ("qwen25vl3b+cfunk", "CF-Unknown", C["orange"]),
      ("qwen25vl3b+naive", "naive margin", C["red"]), ("qwen25vl3b+match_nt", "MATCH w/o twin", C["violet"]),
      ("qwen25vl3b+match_m2d1t1", "MATCH (ours)", C["blue"])]
TR = [t for t in TR if f"{t[0]}|gqa_eval|nec" in E][::-1]
for y, (key, lab, col) in enumerate(TR):
    e = E[f"{key}|gqa_eval|nec"]; nv, tw, acc = e["naive_eca"][0], e["eca"][0], e["acc"][0]
    ax.axhline(y, color=C["grid"], lw=0.5, zorder=0)
    if nv - tw > 0.015:
        ax.annotate("", xy=(tw + 0.012, y), xytext=(nv, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3, mutation_scale=8))
    ax.scatter([nv], [y], s=26, facecolor="white", edgecolor=col, lw=1.1, zorder=3)
    ax.scatter([tw], [y], s=70 if "ours" in lab else 30, marker="*" if "ours" in lab else "o", color=col, edgecolor="white",
               lw=0.5, zorder=4)
    ax.text(0.725, y, f"{acc:.3f}", va="center", ha="center", fontsize=6.6, color=C["ink"],
            fontweight="bold" if "ours" in lab else "normal")
ax.text(0.725, len(TR) - 0.35, "acc.", va="center", ha="center", fontsize=6.6, color=C["ink2"])
ax.set_yticks(range(len(TR)))
ax.set_yticklabels([t[1] for t in TR], fontsize=6.9)
for tl, t in zip(ax.get_yticklabels(), TR):
    tl.set_color(t[2]);  tl.set_fontweight("bold" if "ours" in t[1] else "normal")
ax.set_xlim(-0.02, 0.77); ax.set_ylim(-0.6, len(TR) - 0.1)
ax.set_xticks([0, .1, .2, .3, .4, .5, .6])
ax.axvline(0.69, color=C["grid"], lw=0.8)
ax.set_xlabel("evidence-contingent accuracy on GQA-Evidence")
ax.set_title("(b) naive grounding (hollow) $\\rightarrow$ twin-corrected (filled)", fontsize=8, loc="left", fontweight="bold")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
fig.tight_layout(w_pad=1.6)
fig.savefig(f"{ROOT}/paper/figs/summary.pdf", bbox_inches="tight")
fig.savefig(f"{ROOT}/paper/figs/summary.png", bbox_inches="tight", dpi=200)
print("ok")
