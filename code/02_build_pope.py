"""POPE evidence set with pixel-accurate COCO instance masks.
yes-items (deduplicated over the 3 POPE splits): evidence = union of all instances of the queried
  category (dilated 5 px); the counterfactual answer after evidence removal is known to be "no".
no-items (adversarial split): pseudo-evidence = a present object's mask (controls for artifact-induced
  hallucination: answer must stay "no" under every mask).
"""
import re, numpy as np, cv2, os
from datasets import load_from_disk
from pycocotools.coco import COCO
from pycocotools import mask as mu
from common import *

RNG = np.random.default_rng(2027)
coco = COCO(f"{RAW}/annotations/instances_val2014.json")
name2cat = {c["name"]: c["id"] for c in coco.loadCats(coco.getCatIds())}
fn2id = {im["file_name"].rsplit(".", 1)[0]: im["id"] for im in coco.loadImgs(coco.getImgIds())}
ds = load_from_disk(f"{RAW}/pope")["test"]
os.makedirs(f"{PROC}/pope_img", exist_ok=True)


def obj_of(q):
    m = re.match(r"is there an? (.+?) in the im(?:a|e)ge\??", q.lower().strip())
    return m.group(1) if m else None


def inst_mask(iid, cid, H, W):
    m = np.zeros((H, W), np.uint8)
    for a in coco.loadAnns(coco.getAnnIds(imgIds=iid, catIds=[cid], iscrowd=None)):
        m |= coco.annToMask(a).astype(np.uint8)
    return m


rows, seen = [], set()
ker = np.ones((11, 11), np.uint8)
for r in ds:
    o = obj_of(r["question"])
    iid = fn2id.get(r["image_source"])
    if o is None or iid is None or o not in name2cat:
        continue
    yes = r["answer"].lower() == "yes"
    if (not yes) and r["category"] != "adversarial":
        continue
    key = (r["image_source"], o)
    if key in seen:
        continue
    seen.add(key)
    img = r["image"].convert("RGB")
    W, H = img.size
    if yes:
        m = inst_mask(iid, name2cat[o], H, W)
    else:  # pseudo-evidence: largest present object of another category in the valid area range
        anns = sorted(coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False)), key=lambda a: -a["area"])
        anns = [a for a in anns if 0.01 <= a["area"] / (W * H) <= 0.4]
        if not anns:
            continue
        m = coco.annToMask(anns[int(RNG.integers(len(anns)))]).astype(np.uint8)
    m = cv2.dilate(m, ker)
    frac = m.sum() / (W * H)
    if not (0.005 <= frac <= 0.40):
        continue
    cats_present = {a["category_id"] for a in coco.loadAnns(coco.getAnnIds(imgIds=iid))}
    forbid = m.copy()
    if o in name2cat:  # never let a twin touch the queried category
        forbid |= cv2.dilate(inst_mask(iid, name2cat[o], H, W), ker)
    tw = find_twins(m, forbid, 3, RNG)
    if len(tw) < 3:
        continue
    p = f"{PROC}/pope_img/{r['image_source']}.jpg"
    if not os.path.exists(p):
        img.save(p, quality=95)
    rle = mu.encode(np.asfortranarray(m))
    rle["counts"] = rle["counts"].decode()
    rows.append(dict(qid=f"pope{len(rows)}", image=r["image_source"], question=r["question"],
                     answer="yes" if yes else "no", object=o, structural="exist-" + ("yes" if yes else "no"),
                     W=W, H=H, rle=rle, area=float(frac), twins=tw))
save_jsonl(rows, f"{PROC}/pope_eval.jsonl")
import collections
print(len(rows), collections.Counter(r["answer"] for r in rows))
