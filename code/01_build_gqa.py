"""Build GQA evidence sets.
 eval : val_balanced, 1 question / image, stratified by structural type     -> proc/gqa_eval.jsonl
 dev  : val_balanced, images disjoint from eval (hyper-params, selector fit) -> proc/gqa_dev.jsonl
 train: train_balanced, <=2 questions / image (MATCH fine-tuning)           -> proc/gqa_train.jsonl
 testdev: testdev_balanced (standard accuracy only, no masks)               -> proc/gqa_testdev.jsonl
Evidence R = union of boxes of every object referenced by the question program or by the
answer annotations. Twins = K translated copies of R overlapping the forbidden region
(R + all same-name objects, dilated 4px) by <=10% of |R|.
"""
import json, re, random, collections, numpy as np, cv2, sys
from common import *

RNG = np.random.default_rng(2027)
random.seed(2027)
G = f"{RAW}/gqa"
AMIN, AMAX = 0.01, 0.40
QUOTA = {"query": 1200, "verify": 600, "choose": 450, "logical": 450, "compare": 300}
DEV_QUOTA = {k: v // 4 for k, v in QUOTA.items()}


def rel_ids(q):
    ids = set()
    for k in ("question", "answer", "fullAnswer"):
        ids |= set(q["annotations"][k].values())
    for op in q["semantic"]:
        for m in re.findall(r"\((\d+(?:,\d+)*)\)", op["argument"]):
            ids |= set(m.split(","))
    return ids


def build(q, sg, K):
    if q["types"]["semantic"] == "global":
        return None
    ids = rel_ids(q)
    objs = sg["objects"]
    ids = [i for i in ids if i in objs]
    if not ids:
        return None
    W, H = sg["width"], sg["height"]
    boxes = [(objs[i]["x"], objs[i]["y"], objs[i]["w"], objs[i]["h"]) for i in ids]
    m = boxes_to_mask(boxes, W, H)
    frac = m.sum() / (W * H)
    if not (AMIN <= frac <= AMAX):
        return None
    names = {objs[i]["name"] for i in ids}
    fb = [(o["x"], o["y"], o["w"], o["h"]) for o in objs.values() if o["name"] in names] + boxes
    forbid = cv2.dilate(boxes_to_mask(fb, W, H), np.ones((9, 9), np.uint8))
    tw = find_twins(m, forbid, K, RNG)
    if len(tw) < K:
        return None
    return dict(W=W, H=H, boxes=boxes, area=float(frac), twins=tw,
                names=sorted(names), n_obj=len(ids))


def make(qfile, sgfile, quota, K, per_img, exclude_imgs=set(), shuffle_seed=0):
    Q = json.load(open(qfile))
    SG = json.load(open(sgfile))
    items = list(Q.items())
    random.Random(shuffle_seed).shuffle(items)
    cnt = collections.Counter()
    per = collections.Counter()
    rows = []
    for qid, q in items:
        st = q["types"]["structural"]
        if cnt[st] >= quota.get(st, 0):
            continue
        img = q["imageId"]
        if img in exclude_imgs or per[img] >= per_img or img not in SG:
            continue
        e = build(q, SG[img], K)
        if e is None:
            continue
        rows.append(dict(qid=qid, image=img, question=q["question"], answer=q["answer"],
                         structural=st, semantic=q["types"]["semantic"],
                         detailed=q["types"]["detailed"], **e))
        cnt[st] += 1
        per[img] += 1
        if all(cnt[k] >= v for k, v in quota.items()):
            break
    print(qfile.split("/")[-1], len(rows), dict(cnt))
    return rows


if __name__ == "__main__":
    ev = make(f"{G}/val_balanced_questions.json", f"{G}/val_sceneGraphs.json", QUOTA, 3, 1, shuffle_seed=1)
    save_jsonl(ev, f"{PROC}/gqa_eval.jsonl")
    dv = make(f"{G}/val_balanced_questions.json", f"{G}/val_sceneGraphs.json", DEV_QUOTA, 3, 1,
              exclude_imgs={r["image"] for r in ev}, shuffle_seed=2)
    save_jsonl(dv, f"{PROC}/gqa_dev.jsonl")
    TRQ = {"query": 16000, "verify": 7000, "choose": 5000, "logical": 5000, "compare": 3000}
    tr = make(f"{G}/train_balanced_questions.json", f"{G}/train_sceneGraphs.json", TRQ, 2, 2, shuffle_seed=3)
    save_jsonl(tr, f"{PROC}/gqa_train.jsonl")
    TD = json.load(open(f"{G}/testdev_balanced_questions.json"))
    td = [dict(qid=k, image=v["imageId"], question=v["question"], answer=v["answer"],
               structural=v["types"]["structural"], semantic=v["types"]["semantic"]) for k, v in TD.items()]
    save_jsonl(td, f"{PROC}/gqa_testdev.jsonl")
    print("testdev", len(td))
    a = np.array([r["area"] for r in ev])
    print("eval area mean %.3f median %.3f" % (a.mean(), np.median(a)))
