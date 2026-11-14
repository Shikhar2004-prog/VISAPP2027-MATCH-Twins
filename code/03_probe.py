"""Counterfactual probing of a VLM.

usage: python 03_probe.py MODEL DATASET CONDSET [--n N] [--adapter PATH] [--tag TAG] [--bs B]
 DATASET : gqa_eval | gqa_dev | pope_eval
 CONDSET : main  -> O, N, B:gray, E:gray, T0..T2:gray
           ops   -> E/T0..T2/B for black, blur, noise, inpaint   (first --n items)
           self  -> PE:gray, PT0..PT2:gray using grounder boxes (results/ground/DATASET.jsonl)
Per item & condition we store: greedy answer, log p(gold) (logsumexp over casings),
log p(y_O) where y_O is the greedy answer on the original image.
"""
import argparse, json, os, math, time, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from pycocotools import mask as mu
from common import *
from vlm import VLM

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("dataset"); ap.add_argument("condset")
ap.add_argument("--n", type=int, default=0); ap.add_argument("--adapter", default=None)
ap.add_argument("--tag", default=""); ap.add_argument("--bs", type=int, default=12)
ap.add_argument("--shard", type=int, default=-1); ap.add_argument("--nshard", type=int, default=1)
args = ap.parse_args()

rows = load_jsonl(f"{PROC}/{args.dataset}.jsonl")
if args.n:
    rows = rows[: args.n]
if args.shard >= 0:
    rows = rows[args.shard::args.nshard]
ground = {}
if args.condset == "self":
    for g in load_jsonl(f"{RES}/ground/{args.dataset}.jsonl"):
        ground[g["qid"]] = g
    rows = [r for r in rows if r["qid"] in ground and len(ground[r["qid"]]["twins"]) >= 3]

if args.condset == "main":
    CONDS = ["O", "N", "B:gray", "E:gray", "T0:gray", "T1:gray", "T2:gray"]
elif args.condset == "ops":
    CONDS = ["O"] + [f"{c}:{op}" for op in ["black", "blur", "noise", "inpaint"]
                     for c in ["B", "E", "T0", "T1", "T2"]]
elif args.condset == "self":
    CONDS = ["O", "PE:gray", "PT0:gray", "PT1:gray", "PT2:gray"]
elif args.condset == "plain":
    CONDS = ["O"]
else:
    raise SystemExit("bad condset")

name = args.model + (f"+{args.tag}" if args.tag else "")
out_p = f"{RES}/probe/{name}/{args.dataset}.{args.condset}.jsonl" + (f".shard{args.shard}" if args.shard >= 0 else "")
os.makedirs(os.path.dirname(out_p), exist_ok=True)
done = set()
if os.path.exists(out_p):
    done = {json.loads(l)["qid"] for l in open(out_p)}
rows = [r for r in rows if r["qid"] not in done]
print(f"[{name}] {args.dataset}/{args.condset}: {len(rows)} todo, {len(done)} done", flush=True)


def load_img(r):
    if r["qid"].startswith("pope"):
        return Image.open(f"{PROC}/pope_img/{r['image']}.jpg").convert("RGB")
    return Image.open(f"{GQA_IMG}/{r['image']}.jpg").convert("RGB")


def ev_mask(r):
    if "rle" in r:
        return mu.decode(r["rle"]).astype(np.uint8)
    return boxes_to_mask(r["boxes"], r["W"], r["H"])


def cond_image(r, img, cond):
    if cond == "O":
        return img
    if cond == "N":
        return None
    c, op = cond.split(":")
    seed = abs(hash((r["qid"], cond))) % (2 ** 31)
    if c == "B":
        return apply_op(img, full_mask(img), op, seed)
    if c.startswith("P"):  # self-grounded (predicted) evidence
        g = ground[r["qid"]]
        m = boxes_to_mask(g["boxes"], r["W"], r["H"])
        if c == "PE":
            return apply_op(img, m, op, seed)
        dx, dy = g["twins"][int(c[2:])]
        return apply_op(img, shift_mask(m, dx, dy), op, seed)
    m = ev_mask(r)
    if c == "E":
        return apply_op(img, m, op, seed)
    dx, dy = r["twins"][int(c[1:])]
    return apply_op(img, shift_mask(m, dx, dy), op, seed)


def build(r):
    img = load_img(r)
    if "W" in r and img.size != (r["W"], r["H"]):
        img = img.resize((r["W"], r["H"]))
    return {c: prep_image_safe(cond_image(r, img, c)) for c in CONDS}


from vlm import prep_image as prep_image_safe

m = VLM(args.model, adapter=args.adapter)
pool = ThreadPoolExecutor(16)


def lse(xs):
    mx = max(xs)
    return mx + math.log(sum(math.exp(x - mx) for x in xs))


def score(images, qs, answers):
    """log p(answer) summed over casing variants, batched."""
    I, Q, A, owner = [], [], [], []
    for k, (im, q, a) in enumerate(zip(images, qs, answers)):
        for v in answer_variants(a):
            I.append(im); Q.append(q); A.append(v); owner.append(k)
    out = [[] for _ in answers]
    for s in range(0, len(I), args.bs):
        lp, _ = m.logprob(I[s:s + args.bs], Q[s:s + args.bs], A[s:s + args.bs])
        for o, l in zip(owner[s:s + args.bs], lp):
            out[o].append(l)
    return [lse(o) for o in out]


t0 = time.time()
CH = args.bs * 4
with open(out_p, "a") as fo:
    for s in range(0, len(rows), CH):
        chunk = rows[s:s + CH]
        imgs = list(pool.map(build, chunk))
        res = [dict(qid=r["qid"]) for r in chunk]
        qs = [r["question"] for r in chunk]
        golds = [r["answer"] for r in chunk]
        yO = None
        for cond in CONDS:
            ims = [d[cond] for d in imgs]
            preds = []
            for b in range(0, len(chunk), args.bs):
                preds += m.generate(ims[b:b + args.bs], qs[b:b + args.bs])
            if cond == "O":
                yO = preds
            lg = score(ims, qs, golds)
            # log p(y_O) only when it differs from gold
            need = [] if args.condset == "plain" else [k for k in range(len(chunk)) if norm(yO[k]) != norm(golds[k]) and yO[k]]
            ly = [None] * len(chunk)
            if need:
                sc = score([ims[k] for k in need], [qs[k] for k in need], [yO[k] for k in need])
                for k, v in zip(need, sc):
                    ly[k] = v
            for k in range(len(chunk)):
                res[k][cond] = dict(pred=preds[k], c=correct(preds[k], golds[k]),
                                    lg=round(lg[k], 4), ly=None if ly[k] is None else round(ly[k], 4))
        for r in res:
            fo.write(json.dumps(r) + "\n")
        fo.flush()
        el = time.time() - t0
        print(f"  {s + len(chunk)}/{len(rows)}  {el / 60:.1f} min", flush=True)
print("FINISHED", name, args.dataset, args.condset, flush=True)
