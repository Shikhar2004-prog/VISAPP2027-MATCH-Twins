"""GT-free grounding audit: predict whether a CORRECT answer is grounded (label from the annotated twin test:
twin-majority correct AND evidence-masked wrong), using only test-time signals.  Selector fit on gqa_dev,
evaluated on gqa_eval.  -> results/analysis/ground_audit.json"""
import json, os, glob, numpy as np, importlib.util
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import *

spec = importlib.util.spec_from_file_location("s", f"{ROOT}/code/07_selective.py"); s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
FEATS = {"MSP": ["lo"], "Blind agreement": ["lN", "agree"], "Naive self-drop": ["lo", "naive"],
         "Self-twin DiD (ours)": ["lo", "did", "art"], "Ours + blind": ["lo", "did", "art", "lN", "agree"]}


def build(m, ds):
    mn, sf = s.load(m, ds, "main"), s.load(m, ds, "self")
    if not (mn and sf):
        return None
    meta = {r["qid"]: r for r in load_jsonl(f"{PROC}/{ds}.jsonl")}
    X, y = [], []
    for q, r in mn.items():
        if q not in sf or not r["O"]["c"] or meta[q]["answer"].lower() == "no":
            continue
        t = dict(sf[q]); t["O"] = r["O"]
        lo = s.ylp(r, "O"); pE = s.ylp(t, "PE:gray"); pT = np.mean([s.ylp(t, f"PT{k}:gray") for k in range(3)])
        X.append(dict(lo=lo, naive=lo - pE, did=pT - pE, art=lo - pT, lN=s.ylp(r, "N"),
                      agree=float(norm(r["N"]["pred"]) == norm(r["O"]["pred"]))))
        y.append(int(np.mean([r[f"T{k}:gray"]["c"] for k in range(3)]) >= 0.5 and not r["E:gray"]["c"]))
    return X, np.array(y)


OUT = {}
for mdir in sorted(glob.glob(f"{RES}/probe/*")):
    m = os.path.basename(mdir)
    d, e = build(m, "gqa_dev"), build(m, "gqa_eval")
    if not (d and e) or len(set(d[1])) < 2:
        continue
    (Xd, yd), (Xe, ye) = d, e
    res = dict(n_dev=len(yd), n_test=len(ye), grounded_rate=float(ye.mean()))
    rng = np.random.default_rng(0)
    for name, keys in FEATS.items():
        A = s.mat(Xd, keys); mu, sd = A.mean(0), A.std(0) + 1e-6
        sc = LogisticRegression(max_iter=1000).fit((A - mu) / sd, yd).decision_function((s.mat(Xe, keys) - mu) / sd)
        bs = [roc_auc_score(ye[i], sc[i]) for i in (rng.integers(0, len(ye), len(ye)) for _ in range(500))]
        res[name] = [float(roc_auc_score(ye, sc)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    OUT[m] = res
    print(m, {k: round(v[0], 3) for k, v in res.items() if isinstance(v, list)})
json.dump(OUT, open(f"{RES}/analysis/ground_audit.json", "w"), indent=1)
