"""Two methodology figures:
 paper/figs/twin_build.pdf : how twins are sampled on a real GQA item (evidence, forbidden region, accepted / rejected twins)
 paper/figs/op_gallery.pdf : the five erasure operators on the same evidence + dataset-level effect (Qwen2.5-VL-3B, POPE)"""
import json, numpy as np, cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from PIL import Image
from pycocotools import mask as mu
from common import *

C = dict(blue="#2a78d6", orange="#eb6834", red="#d0342c", gray="#8c8a83", ink="#0b0b0b", ink2="#52514e")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 7.5,
                     "pdf.fonttype": 42})
FIG = f"{ROOT}/paper/figs"

# ------------------------------------------------------------ twin construction (POPE frisbee, COCO instance mask)
r = [x for x in load_jsonl(f"{PROC}/pope_eval.jsonl") if x["qid"] == "pope1700"][0]
img = Image.open(f"{PROC}/pope_img/{r['image']}.jpg").convert("RGB")
W, H = img.size
m = mu.decode(r["rle"]).astype(np.uint8)
forbid = cv2.dilate(m, np.ones((11, 11), np.uint8))
ys, xs = np.nonzero(m); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); area = len(xs)
rng = np.random.default_rng(5)
rejected = []
while len(rejected) < 2:
    dx = int(rng.integers(-x0, W - x1)); dy = int(rng.integers(-y0, H - y1))
    ov = forbid[ys + dy, xs + dx].sum() / area
    if 0.25 < ov < 0.8:
        rejected.append((dx, dy))

fig, ax = plt.subplots(figsize=(3.35, 2.4))
ax.imshow(img)
hatch = np.zeros((H, W, 4)); hatch[forbid.astype(bool)] = [0.92, 0.41, 0.2, 0.35]
ax.imshow(hatch)


def outline(mask, col, ls, lw):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        c = c[:, 0, :]
        ax.plot(np.r_[c[:, 0], c[0, 0]], np.r_[c[:, 1], c[0, 1]], color=col, ls=ls, lw=lw)


outline(m, C["orange"], "-", 2.0)
for dx, dy in rejected:
    outline(shift_mask(m, dx, dy), C["gray"], (0, (2, 2)), 1.2)
    sm = shift_mask(m, dx, dy); yy, xx = np.nonzero(sm)
    ax.text(xx.mean(), yy.mean(), "\u00d7", color="white", fontsize=16, ha="center", va="center", fontweight="bold")
for k, (dx, dy) in enumerate(r["twins"]):
    sm = shift_mask(m, dx, dy); outline(sm, C["blue"], (0, (4, 2)), 1.8)
    yy, xx = np.nonzero(sm)
    ax.text(xx.mean(), yy.mean(), f"$R'_{k + 1}$", color="white", fontsize=9, ha="center", va="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc=C["blue"], ec="none"))
ax.text(xs.mean(), ys.mean(), "$R$", color="white", fontsize=9, ha="center", va="center", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", fc=C["orange"], ec="none"))
ax.set_xticks([]); ax.set_yticks([])
ax.legend(handles=[Line2D([], [], color=C["orange"], lw=2, label="evidence $R$ (COCO mask)"),
                   Patch(fc=(0.92, 0.41, 0.2, 0.35), label="forbidden region $F$"),
                   Line2D([], [], color=C["blue"], lw=1.8, ls="--", label="accepted twins $R'_k=R+\\delta_k$"),
                   Line2D([], [], color=C["gray"], lw=1.2, ls=":", label="rejected: overlaps $F$ by $>$10%")],
          loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=6.4, frameon=False, handlelength=1.6,
          columnspacing=0.8)
fig.tight_layout(pad=0.2)
fig.savefig(f"{FIG}/twin_build.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(f"{FIG}/twin_build.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------ operator gallery (POPE frisbee, zoomed)
p = [x for x in load_jsonl(f"{PROC}/pope_eval.jsonl") if x["qid"] == "pope1700"][0]
im = Image.open(f"{PROC}/pope_img/{p['image']}.jpg").convert("RGB")
mk = mu.decode(p["rle"]).astype(np.uint8)
ys, xs = np.nonzero(mk); pad = 30
cx0, cx1 = max(0, xs.min() - pad), min(im.size[0], xs.max() + pad); cy0, cy1 = max(0, ys.min() - pad), min(im.size[1], ys.max() + pad)
O = json.load(open(f"{RES}/analysis/ops.json"))["qwen25vl3b|pope_eval"]
ops = ["gray", "black", "blur", "noise", "inpaint"]
fig, axes = plt.subplots(1, 6, figsize=(7.05, 1.55), gridspec_kw=dict(wspace=0.08))
views = [("original", im)] + [(o, apply_op(im, mk, o, seed=1)) for o in ops]
for ax, (t, v) in zip(axes, views):
    ax.imshow(np.asarray(v)[cy0:cy1, cx0:cx1]); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#bdbab0")
    ax.set_title(t if t == "original" else f"\\textsc{{{t}}}" if False else t.upper(), fontsize=7.5, pad=2,
                 fontweight="bold", color=C["ink"] if t == "original" else C["orange"])
    if t != "original":
        for j, (lab, val) in enumerate([("$R$ masked: lost", f"{O[t]['flipE'][0] * 100:.0f}%"),
                                        ("twin: lost", f"{O[t]['flipT'][0] * 100:.1f}%"),
                                        ("blank p(yes)", f"{O[t]['prior'][0]:.2f}")]):
            ax.text(0.02, -0.07 - 0.17 * j, lab, transform=ax.transAxes, ha="left", va="top", fontsize=6.1, color=C["ink2"])
            ax.text(0.98, -0.07 - 0.17 * j, val, transform=ax.transAxes, ha="right", va="top", fontsize=6.1, color=C["ink"],
                    fontweight="bold")
    else:
        ax.text(0.5, -0.08, "“Is there a frisbee?”", transform=ax.transAxes, ha="center", va="top", fontsize=6.4,
                color=C["ink2"])
fig.savefig(f"{FIG}/op_gallery.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(f"{FIG}/op_gallery.png", dpi=200, bbox_inches="tight")
print("ok")
