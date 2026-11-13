"""Robustness of the twin control: (i) does the artifact depend on twin distance from the evidence (exchangeability)?
(ii) how much does averaging K=3 twins reduce the spread of the DiD vs K=1 (Prop. 3)?  -> results/analysis/twin_robust.json"""
import json, math, os, glob, numpy as np
from scipy.stats import spearmanr
from common import *

OUT = {}
for p in sorted(glob.glob(f"{RES}/probe/*/*.main.jsonl")):
    m, f = p.split("/")[-2], os.path.basename(p)
    ds = f.split(".")[0]
    if "+" in m or ds not in ("gqa_eval", "pope_eval"):
        continue
    meta = {r["qid"]: r for r in load_jsonl(f"{PROC}/{ds}.jsonl")}
    R = [json.loads(l) for l in open(p)]
    R = [r for r in R if meta[r["qid"]]["answer"] != "no"]
    if len(R) < 200:
        continue
    art, dist, d1, d3 = [], [], [], []
    for r in R:
        mt = meta[r["qid"]]; diag = math.hypot(mt["W"], mt["H"])
        for k in range(3):
            dx, dy = mt["twins"][k]
            art.append(r["O"]["lg"] - r[f"T{k}:gray"]["lg"]); dist.append(math.hypot(dx, dy) / diag)
        lE = r["E:gray"]["lg"]; lT = [r[f"T{k}:gray"]["lg"] for k in range(3)]
        d1.append(lT[0] - lE); d3.append(np.mean(lT) - lE)
    art, dist = np.array(art), np.array(dist)
    rho, pv = spearmanr(dist, art)
    q = np.quantile(dist, [1 / 3, 2 / 3])
    OUT[f"{m}|{ds}"] = dict(n=len(R), rho=float(rho), p=float(pv),
                            art_near=float(art[dist <= q[0]].mean()), art_far=float(art[dist > q[1]].mean()),
                            sd_k1=float(np.std(d1)), sd_k3=float(np.std(d3)))
json.dump(OUT, open(f"{RES}/analysis/twin_robust.json", "w"), indent=1)
rh = [abs(v["rho"]) for v in OUT.values()]
print(f"{len(OUT)} model/dataset pairs; max |rho| = {max(rh):.3f};",
      "SD ratio K3/K1 in [%.3f, %.3f]" % (min(v["sd_k3"] / v["sd_k1"] for v in OUT.values()),
                                         max(v["sd_k3"] / v["sd_k1"] for v in OUT.values())))
