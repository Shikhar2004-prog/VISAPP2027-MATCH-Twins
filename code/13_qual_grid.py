"""Qualitative analysis figure (paper/figs/qual.pdf): the four ways a correct answer can arise, with real
Qwen2.5-VL-3B outputs on GQA-Evidence (original / evidence masked / twin masked / no image)."""
import json, numpy as np, cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from common import *

MODEL = "qwen25vl3b"
EX = [("16760185", "grounded", "#1f8a4c", "answer needs the evidence; twin is harmless"),
      ("02987677", "shortcut", "#c27c00", "survives evidence removal (context / silhouette)"),
      ("13826837", "fragile", "#d0342c", "broken by ANY mask: an artifact, not evidence use"),
      ("16809202", "prior", "#6250d6", "correct even with no image")]
FIG = f"{ROOT}/paper/figs"
C = dict(blue="#2a78d6", orange="#eb6834", ink="#0b0b0b", ink2="#52514e", grid="#bdbab0")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8, "pdf.fonttype": 42})
meta = {r["qid"]: r for r in load_jsonl(f"{PROC}/gqa_eval.jsonl")}
P = {json.loads(l)["qid"]: json.loads(l) for l in open(f"{RES}/probe/{MODEL}/gqa_eval.main.jsonl")}


def outline(ax, mask, col):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        c = c[:, 0, :]
        ax.plot(np.r_[c[:, 0], c[0, 0]], np.r_[c[:, 1], c[0, 1]], color=col, lw=1.1, ls=(0, (3, 1.5)))


FW, FH = 7.05, 2.86
fig = plt.figure(figsize=(FW, FH))
F = lambda x, y, w, h: [x / FW, y / FH, w / FW, h / FH]
BW, BH = 3.45, 1.37
IW, IH = 0.98, 0.62
for i, (qid, cat, col, desc) in enumerate(EX):
    bx, by = 0.04 + (i % 2) * (BW + 0.08), FH - (i // 2 + 1) * (BH + 0.06)
    fig.patches.append(FancyBboxPatch((bx / FW, by / FH), BW / FW, BH / FH, boxstyle="round,pad=0,rounding_size=0.015",
                                      transform=fig.transFigure, fc="#fbfaf7", ec=col, lw=1.0, zorder=-10))
    r, p = meta[qid], P[qid]
    img = Image.open(f"{GQA_IMG}/{r['image']}.jpg").convert("RGB")
    if img.size != (r["W"], r["H"]):
        img = img.resize((r["W"], r["H"]))
    m = boxes_to_mask(r["boxes"], r["W"], r["H"]); dx, dy = r["twins"][0]; mt = shift_mask(m, dx, dy)
    views = [("original", img, None, None, "O"), ("evidence masked", apply_op(img, m, "gray"), m, C["orange"], "E:gray"),
             ("twin masked", apply_op(img, mt, "gray"), mt, C["blue"], "T0:gray")]
    # badge + question
    fig.patches.append(FancyBboxPatch(((bx + 0.07) / FW, (by + BH - 0.22) / FH), 0.78 / FW, 0.17 / FH,
                                      boxstyle="round,pad=0,rounding_size=0.02", transform=fig.transFigure, fc=col, ec="none"))
    fig.text((bx + 0.46) / FW, (by + BH - 0.16) / FH, cat.upper(), color="white", fontsize=7, fontweight="bold",
             ha="center", va="center", family="DejaVu Sans")
    fig.text((bx + 0.92) / FW, (by + BH - 0.135) / FH, desc, color=col, fontsize=6.6, va="center", style="italic")
    fig.text((bx + 0.07) / FW, (by + BH - 0.33) / FH, f"Q: {r['question']}  (gold: {r['answer']})", fontsize=7.2, va="center")
    for j, (t, im, mk, mc, cond) in enumerate(views):
        x0 = bx + 0.07 + j * (IW + 0.06)
        ax = fig.add_axes(F(x0, by + 0.27, IW, IH))
        ax.imshow(im, aspect="auto"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(C["grid"]); sp.set_linewidth(0.6)
        if mk is not None:
            outline(ax, mk, mc)
        ax.set_title(t, fontsize=6.4, pad=1.5, color=C["ink2"])
        a = norm(p[cond]["pred"]); ok = p[cond]["c"]
        fig.text((x0 + IW / 2) / FW, (by + 0.14) / FH, f"“{a}”", ha="center", va="center", fontsize=7.2,
                 color="#1f8a4c" if ok else "#d0342c", fontweight="bold")
    # blind answer
    a = norm(p["N"]["pred"])
    fig.text((bx + 0.07) / FW, (by + 0.04) / FH, "", fontsize=1)
    fig.text((bx + BW - 0.07) / FW, (by + BH - 0.33) / FH, f"no image: “{a}”", ha="right", va="center", fontsize=6.4,
             color="#1f8a4c" if p["N"]["c"] else C["ink2"])
fig.savefig(f"{FIG}/qual.pdf", pad_inches=0); fig.savefig(f"{FIG}/qual.png", dpi=200, pad_inches=0)
print("ok")
