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


FW, FH = 7.05, 2.42
fig = plt.figure(figsize=(FW, FH))
F = lambda x, y, w, h: [x / FW, y / FH, w / FW, h / FH]
W, H = img.size
GREEN, RED = "#1f8a4c", "#d0342c"


def show(x, y, w, k, title, tcol=C["ink"]):
    h = w * H / W
    ax = fig.add_axes(F(x, y, w, h)); ax.imshow(views[k]); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#bdbab0"); sp.set_linewidth(0.8)
    if k == "E": outline(ax, m, C["orange"])
    if k == "T": outline(ax, mt, C["blue"])
    ax.set_title(title, fontsize=8, pad=2.5, loc="left", fontweight="bold", color=tcol)
    return h


def chip(x, y, key, k):
    """answer chip: coloured dot, model, answer, p(yes); green if unchanged vs original, red if flipped"""
    o = out[key]; name = dict((a_, b_) for a_, b_, _ in MODELS)[key]; col = dict((a_, c_) for a_, _, c_ in MODELS)[key]
    ans = o["pred"][{"O": "O", "E": "E:gray", "T": f"T{TW}:gray"}[k]]
    flip = k != "O" and ans != o["pred"]["O"]
    fc = "#fde8e6" if flip else ("#e7f4ec" if k != "O" else "#f1f0ec")
    ec = RED if flip else (GREEN if k != "O" else "#cfccc2")
    bx = FancyBboxPatch((x / FW, (y - 0.085) / FH), 1.32 / FW, 0.17 / FH, boxstyle="round,pad=0.004,rounding_size=0.012",
                        transform=fig.transFigure, fc=fc, ec=ec, lw=0.7)
    fig.patches.append(bx)
    fig.text((x + 0.05) / FW, y / FH, "●", color=col, fontsize=7, va="center")
    fig.text((x + 0.16) / FW, y / FH, name.split("-")[0] if "Smol" in name else "Qwen2.5", fontsize=6.8, va="center", color=C["ink2"])
    fig.text((x + 0.70) / FW, y / FH, f"“{ans}”", fontsize=7.2, va="center", color=RED if flip else C["ink"],
             fontweight="bold" if flip else "normal")
    fig.text((x + 1.29) / FW, y / FH, f"{o[k]:.2f}", fontsize=6.8, va="center", ha="right", color=C["ink2"])


# header
fig.text(0.05 / FW, (FH - 0.05) / FH, "Q: “Is there a frisbee in the image?”", fontsize=9, va="top", fontweight="bold")
fig.text(2.45 / FW, (FH - 0.07) / FH, "gold: yes   |   chips show answer and p(yes)", fontsize=7, va="top", color=C["ink2"])

# (a) hero image
hx, hy, hw = 0.05, 0.62, 1.95
hh = show(hx, hy, hw, "O", "(a) original image")
chip(hx + 0.02, hy - 0.16, "qwen25vl3b", "O"); chip(hx + 0.02, hy - 0.38, "smolvlm2b", "O")
# (b) / (c) small images
sx, sw = 2.78, 1.12
sh = sw * H / W
yb, yc = 1.30, 0.17
show(sx, yb, sw, "E", "(b) evidence removed", C["orange"])
show(sx, yc, sw, "T", "(c) twin removed", C["blue"])
for yy, k in [(yb, "E"), (yc, "T")]:
    chip(sx + sw + 0.08, yy + sh * 0.68, "qwen25vl3b", k); chip(sx + sw + 0.08, yy + sh * 0.25, "smolvlm2b", k)
# arrows from hero to (b),(c)
for yy, col, lab, rad in [(yb + sh / 2, C["orange"], "remove the\nfrisbee", -0.25), (yc + sh / 2, C["blue"], "same mask,\nirrelevant spot", 0.25)]:
    fig.patches.append(matplotlib.patches.FancyArrowPatch(((hx + hw + 0.04) / FW, (hy + hh / 2) / FH), ((sx - 0.04) / FW, yy / FH),
                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9, lw=1.3, color=col,
                       connectionstyle=f"arc3,rad={rad}"))
    fig.text((hx + hw + 0.39) / FW, (yy + (0.16 if yy > hy + hh / 2 else -0.16)) / FH, lab, fontsize=6.6, color=col,
             ha="center", va="center", style="italic")

# (d) verdict
ax = fig.add_axes(F(6.02, 0.74, 0.98, 1.02))
ys = [1, 0]
for y, (key, name, col) in zip(ys, MODELS):
    o = out[key]; ev = o["Tbar"] - o["E"]; ar = o["O"] - o["Tbar"]
    ax.barh(y, ev, color=C["blue"], height=0.46, edgecolor="white", lw=1)
    ax.barh(y, ar, left=ev, color=C["orange"], height=0.46, edgecolor="white", lw=1, hatch="////")
    ax.text(ev / 2, y, f"{ev:.2f}", ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")
    if ar > 0.05:
        ax.text(ev + ar / 2, y + 0.36, f"+{ar:.2f}", ha="center", va="bottom", color=C["orange"], fontsize=6.6, fontweight="bold")
ax.set_yticks(ys); ax.set_yticklabels(["Qwen2.5\n-VL-3B", "SmolVLM2\n-2B"], fontsize=6.8)
ax.set_xlim(0, 1.0); ax.set_ylim(-0.5, 1.6); ax.set_xticks([0, .5, 1]); ax.set_xticklabels(["0", ".5", "1"], fontsize=6.6)
ax.set_xlabel("drop in p(yes)", fontsize=6.8, labelpad=1)
ax.grid(axis="x", color=C["grid"], lw=0.5); ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.set_title("(d) verdict", fontsize=8, loc="left", fontweight="bold", pad=2.5)
# badges
fig.text(5.62 / FW, 0.13 / FH, "■", color=C["blue"], fontsize=8, va="center")
fig.text(5.74 / FW, 0.13 / FH, "evidence", fontsize=6.6, va="center")
fig.text(6.32 / FW, 0.13 / FH, "■", color=C["orange"], fontsize=8, va="center")
fig.text(6.44 / FW, 0.13 / FH, "mask artifact", fontsize=6.6, va="center")
for txt, col, y in [("✓ Qwen: grounded", GREEN, 2.30), ("⚠ Smol: 40% artifact", RED, 2.12)]:
    fig.text(5.62 / FW, y / FH, txt, fontsize=6.4, color=col, fontweight="bold", va="center", family="DejaVu Sans")
fig.savefig(f"{FIG}/teaser.pdf", pad_inches=0.0)
fig.savefig(f"{FIG}/teaser.png", pad_inches=0.0, dpi=220)

# thumbnails for the TikZ architecture figure (with coloured mask outlines)
for k, mk, col in [("O", None, None), ("E", m, (235, 104, 52)), ("T", mt, (42, 120, 214))]:
    a = np.asarray(views[k]).copy()
    if mk is not None:
        cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(a, cs, -1, col, 4)
    Image.fromarray(a).resize((300, 200), Image.LANCZOS).save(f"{FIG}/arch_{k}.png")
print({k: {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in o.items()} for k, o in out.items()})
