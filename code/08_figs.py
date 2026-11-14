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
NAMES = {"smolvlm256m": "SmolVLM-256M", "smolvlm500m": "SmolVLM-500M", "smolvlm2b": "SmolVLM2-2B", "qwen2vl2b": "Qwen2-VL-2B", "internvl3_2b": "InternVL3-2B",
         "qwen25vl3b": "Qwen2.5-VL-3B", "qwen3vl4b": "Qwen3-VL-4B", "qwen25vl7b": "Qwen2.5-VL-7B",
         "llavaov7b": "LLaVA-OV-7B", "internvl3_8b": "InternVL3-8B", "qwen3vl8b": "Qwen3-VL-8B"}
ORDER = list(NAMES)


def J(n):
    p = f"{A}/{n}.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def fig_decomp():
    D = J("decomp")
    dss = [(d, t) for d, t in [("gqa_eval", "GQA-Evidence"), ("pope_eval", "POPE-Evidence (yes items)")]
           if any(k.endswith(f"|{d}|nec") and "+" not in k for k in D)]
    fig, axes = plt.subplots(1, len(dss), figsize=(3.45 * len(dss), 1.72), squeeze=False)
    parts = [("free", "evidence-free support $p_E$", "#c9c7bf", ""), ("evidence", "evidence (twin DiD)", C["blue"], ""),
             ("artifact", "mask artifact", C["orange"], "////")]
    for ax, (ds, title) in zip(axes[0], dss):
        ms = [m for m in ORDER if f"{m}|{ds}|nec" in D]
        for i, m in enumerate(ms):
            d = D[f"{m}|{ds}|nec"]
            vals = {"free": d["prior"][0] + d["context"][0], "evidence": d["evidence"][0], "artifact": d["artifact"][0]}
            lp, ln = 0.0, 0.0
            for k, lab, col, h in parts:
                v = vals[k]
                left = lp if v >= 0 else ln
                ax.barh(i, v, left=left, color=col, height=0.62, edgecolor="white", linewidth=0.8, hatch=h, label=lab if i == 0 else None)
                if v >= 0: lp += v
                else: ln += v
            ax.text(lp + 0.015, i, f"{d['evidence'][0] / d['pO'][0] * 100:.0f}%", va="center", fontsize=6.6, color=C["ink2"])
        ax.set_yticks(range(len(ms))); ax.set_yticklabels([NAMES[m] for m in ms], fontsize=7.2)
        ax.axvline(0, color=C["ink2"], lw=0.6)
        ax.set_xlim(min(-0.02, ax.get_xlim()[0]), 1.08)
        ax.set_xlabel("mean $p$(gold answer); label = evidence share", fontsize=7.2)
        ax.set_title(title, fontsize=8.3, loc="left", fontweight="bold")
        ax.grid(axis="x", color=C["grid"], lw=0.5); ax.set_axisbelow(True)
        ax.invert_yaxis()
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=7.2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{FIG}/decomp.pdf", bbox_inches="tight"); plt.close(fig)


def fig_bytype(model="qwen25vl3b"):
    B = J("bytype")
    if not any(k.startswith(model + "|") for k in B):
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.95), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    types = [t for t in ["choose", "verify", "logical", "compare", "query"] if f"{model}|structural|{t}" in B]
    x = np.arange(len(types))
    acc = [B[f"{model}|structural|{t}"]["hard"]["acc"][0] for t in types]
    eca = [B[f"{model}|structural|{t}"]["hard"]["eca"][0] for t in types]
    ax.bar(x - 0.19, acc, 0.36, color="#c9c7bf", label="accuracy", edgecolor="white")
    ax.bar(x + 0.19, eca, 0.36, color=C["blue"], label="evidence-contingent acc. (ECA)", edgecolor="white")
    for xi, a_, e_ in zip(x, acc, eca):
        ax.text(xi + 0.19, e_ + 0.015, f"{e_ / a_ * 100:.0f}%", ha="center", fontsize=6.4, color=C["ink2"])
    ax.set_xticks(x); ax.set_xticklabels(types); ax.set_ylim(0, 1)
    ax.set_title("(a) by GQA question type (label = grounded share)", fontsize=8.0, loc="left", fontweight="bold")
    ax.grid(axis="y", color=C["grid"], lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=6.8, frameon=False)
    ax = axes[1]
    bins = [k for k in B if k.startswith(f"{model}|area|")]
    bins = sorted(bins, key=lambda k: float(k.split("|")[2].split("-")[0]))
    lab = [k.split("|")[2] for k in bins]
    lab = [f"{float(a) * 100:.0f}-{float(b) * 100:.0f}%" for a, b in (l_.split("-") for l_ in lab)]
    acc = [B[k]["hard"]["acc"][0] for k in bins]; eca = [B[k]["hard"]["eca"][0] for k in bins]
    lo = [B[k]["hard"]["eca"][1] for k in bins]; hi = [B[k]["hard"]["eca"][2] for k in bins]
    xx = np.arange(len(bins))
    ax.plot(xx, acc, "-o", color="#a3a198", ms=4, lw=1.4, label="accuracy")
    ax.plot(xx, eca, "-s", color=C["blue"], ms=4, lw=1.6, label="ECA")
    ax.fill_between(xx, lo, hi, color=C["blue"], alpha=0.15, lw=0)
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=7); ax.set_ylim(0, 1)
    ax.set_xlabel("evidence area (% of image)", fontsize=7.2)
    ax.set_title("(b) by evidence size", fontsize=8.0, loc="left", fontweight="bold")
    ax.grid(axis="y", color=C["grid"], lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="center right", fontsize=6.8, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/bytype.pdf", bbox_inches="tight"); plt.close(fig)


def fig_ops():
    O = J("ops")
    ms = [m for m in ORDER if f"{m}|pope_eval" in O]
    if not ms:
        return
    ops = ["gray", "black", "blur", "noise", "inpaint"]
    cols = [C["violet"], C["blue"], C["aqua"], C["orange"], C["magenta"], C["green"]]
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.35))
    x = np.arange(len(ops))
    ax = axes[0]
    for i, m in enumerate(ms):
        v = O[f"{m}|pope_eval"]
        did = np.array([v[o]["did"][0] for o in ops]); nv = np.array([v[o]["naive"][0] for o in ops])
        ax.plot(x, did / did[0], "-o", color=cols[i], ms=4, lw=1.6, label=NAMES[m])
        ax.plot(x, nv / nv[0], ":", color=cols[i], lw=1.1)
    ax.axhline(1, color=C["ink2"], lw=0.5)
    ax.set_xticks(x); ax.set_xticklabels(ops)
    ax.set_ylabel("effect relative to gray")
    ax.set_title("(a) evidence effect relative to gray\n     (solid: twin DiD, dotted: naive drop)", fontsize=7.6, loc="left", fontweight="bold")
    ax.grid(axis="y", color=C["grid"], lw=0.5); ax.set_axisbelow(True)
    ax.legend(fontsize=6.6, loc="upper left", frameon=False, ncol=2, columnspacing=0.8, handlelength=1.4)
    ax.set_ylim(0.65, 1.55)
    ax = axes[1]
    w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        v = O[f"{m}|pope_eval"]
        ft = [v[o]["flipT"][0] * 100 for o in ops]
        ax.bar(x + (i - (len(ms) - 1) / 2) * w, ft, w * 0.92, color=cols[i], label=NAMES[m], edgecolor="white", lw=0.5)
    ax.set_xticks(x); ax.set_xticklabels(ops)
    ax.set_ylabel("correct answers lost to a twin (%)")
    ax.set_title("(b) mask artifact by operator", fontsize=7.8, loc="left", fontweight="bold")
    ax.grid(axis="y", color=C["grid"], lw=0.5); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(f"{FIG}/ops.pdf", bbox_inches="tight"); plt.close(fig)


def fig_bytype(model="qwen25vl3b"):
    B = J("bytype")
    if not any(k.startswith(model + "|") for k in B):
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.95), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    types = [t for t in ["choose", "verify", "logical", "compare", "query"] if f"{model}|structural|{t}" in B]
    x = np.arange(len(types))
    acc = [B[f"{model}|structural|{t}"]["hard"]["acc"][0] for t in types]
    eca = [B[f"{model}|structural|{t}"]["hard"]["eca"][0] for t in types]
    ax.bar(x - 0.19, acc, 0.36, color="#c9c7bf", label="accuracy", edgecolor="white")
    ax.bar(x + 0.19, eca, 0.36, color=C["blue"], label="evidence-contingent acc. (ECA)", edgecolor="white")
    for xi, a_, e_ in zip(x, acc, eca):
        ax.text(xi + 0.19, e_ + 0.015, f"{e_ / a_ * 100:.0f}%", ha="center", fontsize=6.4, color=C["ink2"])
    ax.set_xticks(x); ax.set_xticklabels(types); ax.set_ylim(0, 1)
    ax.set_title("(a) by GQA question type (label = grounded share)", fontsize=8.0, loc="left", fontweight="bold")
    ax.grid(axis="y", color=C["grid"], lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=6.8, frameon=False)
    ax = axes[1]
    bins = [k for k in B if k.startswith(f"{model}|area|")]
    bins = sorted(bins, key=lambda k: float(k.split("|")[2].split("-")[0]))
    lab = [k.split("|")[2] for k in bins]
    lab = [f"{float(a) * 100:.0f}-{float(b) * 100:.0f}%" for a, b in (l_.split("-") for l_ in lab)]
    acc = [B[k]["hard"]["acc"][0] for k in bins]; eca = [B[k]["hard"]["eca"][0] for k in bins]
    lo = [B[k]["hard"]["eca"][1] for k in bins]; hi = [B[k]["hard"]["eca"][2] for k in bins]
    xx = np.arange(len(bins))
    ax.plot(xx, acc, "-o", color="#a3a198", ms=4, lw=1.4, label="accuracy")
    ax.plot(xx, eca, "-s", color=C["blue"], ms=4, lw=1.6, label="ECA")
    ax.fill_between(xx, lo, hi, color=C["blue"], alpha=0.15, lw=0)
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=7); ax.set_ylim(0, 1)
    ax.set_xlabel("evidence area (% of image)", fontsize=7.2)
    ax.set_title("(b) by evidence size", fontsize=8.0, loc="left", fontweight="bold")
    ax.grid(axis="y", color=C["grid"], lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="center right", fontsize=6.8, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/bytype.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    fig_decomp()
    fig_ops()
    fig_bytype()
    print("figs ->", FIG, os.listdir(FIG))
