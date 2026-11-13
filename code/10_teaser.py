"""Motivation figure (paper/figs/teaser.pdf) + thumbnails for the architecture figure (paper/figs/arch_*.png).
Example: POPE item pope1700 ("Is there a frisbee in the image?"), real model outputs from results/probe."""
import json, math, numpy as np, cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from pycocotools import mask as mu
from common import *

QID, TW = "pope1700", 1
FIG = f"{ROOT}/paper/figs"
C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", magenta="#e87ba4", violet="#6250d6",
         ink="#0b0b0b", ink2="#52514e", grid="#e6e5e0", soft="#f4f3ef")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
MODELS = [("qwen25vl3b", "Qwen2.5-VL-3B", C["blue"]), ("smolvlm2b", "SmolVLM2-2B", C["violet"])]

r = [x for x in load_jsonl(f"{PROC}/pope_eval.jsonl") if x["qid"] == QID][0]
img = Image.open(f"{PROC}/pope_img/{r['image']}.jpg").convert("RGB")
m = mu.decode(r["rle"]).astype(np.uint8)
dx, dy = r["twins"][TW]
mt = shift_mask(m, dx, dy)
views = {"O": img, "E": apply_op(img, m, "gray"), "T": apply_op(img, mt, "gray")}

out = {}
for key, name, col in MODELS:
    for l in open(f"{RES}/probe/{key}/pope_eval.main.jsonl"):
        x = json.loads(l)
        if x["qid"] == QID:
            p = lambda c: math.exp(x[c]["lg"])
            out[key] = dict(O=p("O"), E=p("E:gray"), T=p(f"T{TW}:gray"),
                            Tbar=np.mean([p(f"T{k}:gray") for k in range(3)]),
                            pred={c: norm(x[c]["pred"]) for c in ["O", "E:gray", f"T{TW}:gray"]})


def outline(ax, mask, col):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        c = c[:, 0, :]
        ax.plot(np.r_[c[:, 0], c[0, 0]], np.r_[c[:, 1], c[0, 1]], color=col, lw=1.3, ls=(0, (3, 1.6)))


FW, FH = 7.05, 2.06
fig = plt.figure(figsize=(FW, FH))
F = lambda x, y, w, h: [x / FW, y / FH, w / FW, h / FH]          # inches -> figure fraction
W, H = img.size
IW = 1.56; IH = IW * H / W; Y0 = 0.62
x0s = [0.02, 1.70, 3.38]
titles = ["(a) original image", "(b) evidence removed", "(c) twin removed"]
subs = ["", "frisbee masked (orange outline)", "same shape and operator, on grass"]
keys = ["O", "E", "T"]
pcond = {"O": "O", "E": "E:gray", "T": f"T{TW}:gray"}
for x0, t, s_, k in zip(x0s, titles, subs, keys):
    ax = fig.add_axes(F(x0, Y0, IW, IH))
    ax.imshow(views[k]); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(C["grid"]); sp.set_linewidth(0.8)
    if k == "E":
        outline(ax, m, C["orange"])
    if k == "T":
        outline(ax, mt, C["blue"])
    ax.set_title(t, fontsize=8.3, pad=2.5, loc="left", color=C["ink"], fontweight="bold")
    if s_:
        fig.text(x0 / FW, (Y0 - 0.07) / FH, s_, fontsize=6.6, color=C["ink2"], va="top", style="italic")
    for j, (key, name, col) in enumerate(MODELS):
        o = out[key]; pv = o[k]; ans = o["pred"][pcond[k]]
        yy = (Y0 - 0.27 - 0.17 * j) / FH
        flip = k != "O" and ans != o["pred"]["O"]
        fig.text((x0 + 0.02) / FW, yy, "●", color=col, fontsize=8, va="center")
        fig.text((x0 + 0.17) / FW, yy, f"“{ans}”", fontsize=7.6, va="center", color=C["ink"],
                 fontweight="bold" if flip else "normal")
        fig.text((x0 + IW) / FW, yy, f"p(yes) = {pv:.2f}", fontsize=7.6, va="center", ha="right", color=C["ink"],
                 fontweight="bold" if flip else "normal")
# header: question + model key
fig.text(0.02 / FW, (FH - 0.06) / FH, "Q: “Is there a frisbee in the image?”  (gold: yes)", fontsize=8.6,
         color=C["ink"], va="top")
kx = 4.05
for key, name, col in MODELS:
    fig.text(kx / FW, (FH - 0.05) / FH, "\u25CF", color=col, fontsize=8.5, va="top")
    fig.text((kx + 0.13) / FW, (FH - 0.06) / FH, name, fontsize=7.8, va="top", color=C["ink"])
    kx += 1.15

# (d) decomposition of the drop
ax = fig.add_axes(F(5.72, Y0, 1.28, IH + 0.02))
ys = [1, 0]
for y, (key, name, col) in zip(ys, MODELS):
    o = out[key]
    ev = o["Tbar"] - o["E"]; ar = o["O"] - o["Tbar"]
    ax.barh(y, ev, color=C["blue"], height=0.5, edgecolor="white", lw=1.0)
    ax.barh(y, ar, left=ev, color=C["orange"], height=0.5, edgecolor="white", lw=1.0, hatch="////")
    ax.text(ev / 2, y, f"{ev:.2f}", ha="center", va="center", color="white", fontsize=7, fontweight="bold")
    if ar > 0.05:
        ax.text(ev + ar / 2, y + 0.38, f"artifact {ar:.2f}", ha="center", va="bottom", color=C["orange"], fontsize=6.6,
                fontweight="bold")
    ax.plot([o["O"] - o["E"]] * 2, [y - 0.32, y + 0.32], color=C["ink"], lw=1.0)
ax.set_yticks(ys); ax.set_yticklabels(["Qwen2.5\n-VL-3B", "SmolVLM2\n-2B"], fontsize=7)
ax.set_xlim(0, 1.0); ax.set_ylim(-0.5, 1.75)
ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", ".5", "1"]); ax.tick_params(axis="x", labelsize=7)
ax.set_xlabel("drop in p(yes)  (| = naive)", fontsize=7)
ax.grid(axis="x", color=C["grid"], lw=0.5); ax.set_axisbelow(True)
ax.set_title("(d) evidence vs. artifact", fontsize=8.3, pad=2.5, loc="left", fontweight="bold")
h1 = plt.Rectangle((0, 0), 1, 1, color=C["blue"])
h2 = plt.Rectangle((0, 0), 1, 1, facecolor=C["orange"], hatch="////", edgecolor="white")
fig.legend([h1, h2], ["evidence (twin DiD)", "mask artifact"], loc="lower left",
           bbox_to_anchor=(5.30 / FW, 0.0), ncol=2, fontsize=6.8, frameon=False, handlelength=1.2, columnspacing=0.8,
           handletextpad=0.4)
fig.savefig(f"{FIG}/teaser.pdf", pad_inches=0.0)
fig.savefig(f"{FIG}/teaser.png", pad_inches=0.0, dpi=200)

# thumbnails for the TikZ architecture figure (with coloured mask outlines)
for k, mk, col in [("O", None, None), ("E", m, (235, 104, 52)), ("T", mt, (42, 120, 214))]:
    a = np.asarray(views[k]).copy()
    if mk is not None:
        cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(a, cs, -1, col, 4)
    Image.fromarray(a).resize((300, 200), Image.LANCZOS).save(f"{FIG}/arch_{k}.png")
print({k: {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in o.items()} for k, o in out.items()})
