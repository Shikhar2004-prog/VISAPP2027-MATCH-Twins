"""Paper figures (matplotlib -> PDF in paper/figs). Palette: validated reference categorical slots."""
import json, os, math, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

FIG = f"{ROOT}/paper/figs"
os.makedirs(FIG, exist_ok=True)
A = f"{RES}/analysis"
C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100", magenta="#e87ba4",
         green="#008300", violet="#6250d6", red="#e34948", ink="#0b0b0b", ink2="#52514e", grid="#e6e5e0")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": C["ink2"], "axes.linewidth": 0.6,
                     "axes.labelcolor": C["ink"], "xtick.color": C["ink2"], "ytick.color": C["ink2"],
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42})
NAMES = {"smolvlm2b": "SmolVLM2-2B", "qwen2vl2b": "Qwen2-VL-2B", "internvl3_2b": "InternVL3-2B",
         "qwen25vl3b": "Qwen2.5-VL-3B", "qwen3vl4b": "Qwen3-VL-4B", "qwen25vl7b": "Qwen2.5-VL-7B",
         "llavaov7b": "LLaVA-OV-7B", "internvl3_8b": "InternVL3-8B", "qwen3vl8b": "Qwen3-VL-8B"}
ORDER = list(NAMES)


def J(n):
    p = f"{A}/{n}.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def fig_decomp():
    D = J("decomp")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.35), sharey=True)
    parts = [("prior", "prior $p_B$", C["yellow"], ""), ("context", "context $p_E{-}p_B$", C["aqua"], ""),
             ("evidence", "evidence (twin DiD)", C["blue"], ""), ("artifact", "artifact $p_O{-}\\bar p_T$", C["orange"], "////")]
    for ax, ds, title in [(axes[0], "gqa_eval", "GQA-Evidence"), (axes[1], "pope_eval", "POPE-Evidence (yes)")]:
        ms = [m for m in ORDER if f"{m}|{ds}|nec" in D]
        y = np.arange(len(ms))
        for i, m in enumerate(ms):
            d = D[f"{m}|{ds}|nec"]
            left_pos, left_neg = 0.0, 0.0
            for k, lab, col, h in parts:
                v = d[k][0]
                if v >= 0:
                    ax.barh(i, v, left=left_pos, color=col, height=0.62, edgecolor="white", linewidth=0.8, hatch=h,
                            label=lab if i == 0 else None)
                    left_pos += v
                else:
                    ax.barh(i, v, left=left_neg, color=col, height=0.62, edgecolor="white", linewidth=0.8, hatch=h,
                            label=lab if i == 0 else None)
                    left_neg += v
            ax.plot([d["pO"][0]], [i], marker="|", color=C["ink"], ms=9, mew=1.4)
        ax.set_yticks(y); ax.set_yticklabels([NAMES[m] for m in ms])
        ax.axvline(0, color=C["ink2"], lw=0.6)
        ax.set_xlabel("mean probability of the gold answer")
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="x", color=C["grid"], lw=0.5); ax.set_axisbelow(True)
        ax.invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.06), fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{FIG}/decomp.pdf", bbox_inches="tight"); plt.close(fig)


def fig_ops():
    O = J("ops")
    keys = [k for k in O if k.endswith("|gqa_eval") or k.endswith("|pope_eval")]
    if not keys:
        return
    ops = ["gray", "black", "blur", "noise", "inpaint"]
    dss = [d for d in ["gqa_eval", "pope_eval"] if any(k.endswith(d) for k in keys)]
    fig, axes = plt.subplots(1, len(dss), figsize=(3.4 * len(dss), 2.3), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        ms = [k for k in keys if k.endswith(ds)]
        ms = sorted(ms, key=lambda k: ORDER.index(k.split("|")[0].split("+")[0]) if k.split("|")[0] in ORDER else 99)
        x = np.arange(len(ops))
        w = 0.8 / max(1, len(ms))
        for j, k in enumerate(ms):
            nv = [O[k][o]["naive"][0] for o in ops]; dd = [O[k][o]["did"][0] for o in ops]
            off = (j - (len(ms) - 1) / 2) * w
            ax.plot(x + off, nv, "o", color=C["orange"], ms=4.5, mec="white", mew=0.6, label="naive drop $D$" if j == 0 else None)
            ax.plot(x + off, dd, "s", color=C["blue"], ms=4.5, mec="white", mew=0.6, label="twin DiD $\\hat\\Delta$" if j == 0 else None)
            for xi, a, b in zip(x + off, nv, dd):
                ax.plot([xi, xi], [a, b], color=C["grid"], lw=0.8, zorder=0)
        ax.set_xticks(x); ax.set_xticklabels(ops)
        ax.set_ylabel("log-likelihood drop (nats)")
        ax.set_title({"gqa_eval": "GQA-Evidence", "pope_eval": "POPE-Evidence"}[ds] + f"  ({len(ms)} models)", fontsize=8.5)
        ax.grid(axis="y", color=C["grid"], lw=0.5); ax.set_axisbelow(True)
    axes[0][0].legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(f"{FIG}/ops.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    fig_decomp()
    fig_ops()
    print("figs ->", FIG, os.listdir(FIG))
