"""Qualitative figure: the mask shortcut learned by CF-Unknown training (paper/figs/shortcut.pdf).
Real outputs of Qwen2.5-VL-3B (base) and the CF-Unknown fine-tuned model on one GQA-Evidence item."""
import json, math, numpy as np, cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from common import *

QID, TW = "01892667", 0
FIG = f"{ROOT}/paper/figs"
C = dict(blue="#2a78d6", orange="#eb6834", red="#e34948", ink="#0b0b0b", ink2="#52514e", grid="#e6e5e0")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42})
MODELS = [("qwen25vl3b", "base", C["blue"]), ("qwen25vl3b+cfunk", "CF-Unknown", C["red"])]
r = [x for x in load_jsonl(f"{PROC}/gqa_eval.jsonl") if x["qid"] == QID][0]
img = Image.open(f"{GQA_IMG}/{r['image']}.jpg").convert("RGB")
m = boxes_to_mask(r["boxes"], r["W"], r["H"]); dx, dy = r["twins"][TW]; mt = shift_mask(m, dx, dy)
views = {"O": img, "E": apply_op(img, m, "gray"), "T": apply_op(img, mt, "gray")}
cond = {"O": "O", "E": "E:gray", "T": f"T{TW}:gray"}
out = {}
for key, _, _ in MODELS:
    for l in open(f"{RES}/probe/{key}/gqa_eval.main.jsonl"):
        x = json.loads(l)
        if x["qid"] == QID:
            out[key] = {k: norm(x[c]["pred"]) for k, c in cond.items()}


def outline(ax, mask, col):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        c = c[:, 0, :]
        ax.plot(np.r_[c[:, 0], c[0, 0]], np.r_[c[:, 1], c[0, 1]], color=col, lw=1.2, ls=(0, (3, 1.6)))


FW, FH = 3.45, 1.72
fig = plt.figure(figsize=(FW, FH))
F = lambda x, y, w, h: [x / FW, y / FH, w / FW, h / FH]
W, H = img.size
IW = 1.08; IH = IW * H / W; Y0 = 0.52
titles = {"O": "original", "E": "evidence masked", "T": "twin masked"}
for i, k in enumerate(["O", "E", "T"]):
    x0 = 0.03 + i * (IW + 0.06)
    ax = fig.add_axes(F(x0, Y0, IW, IH)); ax.imshow(views[k]); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(C["grid"])
    if k == "E": outline(ax, m, C["orange"])
    if k == "T": outline(ax, mt, C["blue"])
    ax.set_title(titles[k], fontsize=7.6, pad=2, loc="left", fontweight="bold")
    for j, (key, name, col) in enumerate(MODELS):
        a = out[key][k]
        bad = (k == "T" and a != out[key]["O"])
        fig.text((x0 + 0.01) / FW, (Y0 - 0.14 - 0.15 * j) / FH, "●", color=col, fontsize=7, va="center")
        fig.text((x0 + 0.12) / FW, (Y0 - 0.14 - 0.15 * j) / FH, f"“{a}”", fontsize=7.2, va="center",
                 color=C["red"] if bad else C["ink"], fontweight="bold" if bad else "normal")
fig.text(0.03 / FW, (FH - 0.04) / FH, f"Q: “{r['question']}”  (gold: {r['answer']})", fontsize=7.4, va="top")
fig.text(0.03 / FW, 0.02 / FH, "● base Qwen2.5-VL-3B    ", color=C["blue"], fontsize=6.8, va="bottom")
fig.text(1.55 / FW, 0.02 / FH, "● after CF-Unknown fine-tuning", color=C["red"], fontsize=6.8, va="bottom")
fig.savefig(f"{FIG}/shortcut.pdf", pad_inches=0); fig.savefig(f"{FIG}/shortcut.png", dpi=220, pad_inches=0)
print(out)
