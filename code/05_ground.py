"""GT-free evidence grounding with a shared grounder VLM (default Qwen3-VL-8B, 0-1000 relative boxes).
usage: python 05_ground.py DATASET [--grounder qwen3vl8b] [--n N]
Writes results/ground[_G]/DATASET.jsonl : qid, boxes (pixel xywh), twins (computed from predicted mask only).
"""
import argparse, json, re, os, numpy as np, cv2, torch
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from common import *
from vlm import VLM, prep_image

ap = argparse.ArgumentParser()
ap.add_argument("dataset"); ap.add_argument("--grounder", default="qwen3vl8b")
ap.add_argument("--n", type=int, default=0); ap.add_argument("--bs", type=int, default=8)
args = ap.parse_args()
sub = "" if args.grounder == "qwen3vl8b" else "_" + args.grounder
out_p = f"{RES}/ground{sub}/{args.dataset}.jsonl"
os.makedirs(os.path.dirname(out_p), exist_ok=True)
rows = load_jsonl(f"{PROC}/{args.dataset}.jsonl")
if args.n:
    rows = rows[: args.n]
done = {json.loads(l)["qid"] for l in open(out_p)} if os.path.exists(out_p) else set()
rows = [r for r in rows if r["qid"] not in done]
PROMPT = ("Question about this image: \"{q}\"\nDo not answer the question. Instead, locate every object or "
          "region that must be inspected to answer it. Output a JSON list like "
          "[{{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"name\"}}].")
m = VLM(args.grounder)
RNG = np.random.default_rng(7)


def load_img(r):
    if r["qid"].startswith("pope"):
        return Image.open(f"{PROC}/pope_img/{r['image']}.jpg").convert("RGB")
    return Image.open(f"{GQA_IMG}/{r['image']}.jpg").convert("RGB")


@torch.inference_mode()
def gen(images, prompts):
    texts = [m.proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}],
                                         add_generation_prompt=True) for p in prompts]
    enc = m.proc(text=texts, images=images, return_tensors="pt", padding=True).to(m.device)
    out = m.model.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=m.tok.pad_token_id)
    return m.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def parse(txt, W, H):
    boxes = []
    for b in re.findall(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", txt):
        x1, y1, x2, y2 = [float(v) for v in b]
        x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
        bx = (x1 / 1000 * W, y1 / 1000 * H, (x2 - x1) / 1000 * W, (y2 - y1) / 1000 * H)
        if bx[2] > 2 and bx[3] > 2:
            boxes.append([round(v, 1) for v in bx])
    return boxes[:6]


pool = ThreadPoolExecutor(8)
with open(out_p, "a") as fo:
    for s in range(0, len(rows), args.bs):
        ch = rows[s:s + args.bs]
        ims = list(pool.map(load_img, ch))
        ims = [i.resize((r["W"], r["H"])) if i.size != (r["W"], r["H"]) else i for i, r in zip(ims, ch)]
        outs = gen([prep_image(i) for i in ims], [PROMPT.format(q=r["question"]) for r in ch])
        for r, o in zip(ch, outs):
            W, H = r["W"], r["H"]
            bx = parse(o, W, H)
            mk = boxes_to_mask(bx, W, H)
            frac = float(mk.sum() / (W * H))
            tw = []
            if 0 < frac <= 0.6:
                forbid = cv2.dilate(mk, np.ones((9, 9), np.uint8))
                tw = find_twins(mk, forbid, 3, RNG)
            if "boxes" in r:
                gt = boxes_to_mask(r["boxes"], W, H)
            else:
                from pycocotools import mask as mu
                gt = mu.decode(r["rle"])
            inter = float((gt & mk).sum()); uni = float((gt | mk).sum())
            fo.write(json.dumps(dict(qid=r["qid"], raw=o[:400], boxes=bx, area=frac, twins=tw,
                                     iou=inter / uni if uni else 0.0,
                                     cov=inter / max(1.0, float(gt.sum())))) + "\n")
        fo.flush()
        print(f"{s + len(ch)}/{len(rows)}", flush=True)
print("FINISHED ground", args.dataset)
