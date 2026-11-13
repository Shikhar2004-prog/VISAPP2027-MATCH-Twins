r"""GT-free selective prediction with the self-grounded twin test.

Selectors (logistic regression fit on gqa_dev, evaluated on gqa_eval and transferred to pope_eval):
  MSP       : log p(y_O|x)
  +Blind    : + log p(y_O|no image), agree(y_O, y_N)
  +Naive    : + [log p(y_O|x) - log p(y_O|x \ R^)]               (self-grounded, no twin)
  +Twin(ours): + [mean_k log p(y_O|x \ R'^_k) - log p(y_O|x \ R^)] + twin artifact term
  Oracle    : as Twin but with the annotated evidence R (upper bound, needs GT)
Metrics: AURC (lower better), AUROC for error detection, selective accuracy at 50/80% coverage.
"""
import json, os, glob, math, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common import *

RES_P = f"{RES}/probe"
RNG = np.random.default_rng(0)


def load(m, ds, cs):
    p = f"{RES_P}/{m}/{ds}.{cs}.jsonl"
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p)} if os.path.exists(p) else None


def ylp(r, c):
    x = r[c]
    if r["O"]["c"]:
        return x["lg"]
    return x["ly"] if x["ly"] is not None else x["lg"]


def feats(main, selfp):
    X, y, q = [], [], []
    for qid, r in main.items():
        s = selfp.get(qid) if selfp else None
        lo = ylp(r, "O")
        lN = ylp(r, "N")
        agree = float(norm(r["N"]["pred"]) == norm(r["O"]["pred"]))
        gE = ylp(r, "E:gray"); gT = np.mean([ylp(r, f"T{k}:gray") for k in range(3)])
        if s is not None:
            sO = s["O"]; s = dict(s); s["O"] = r["O"]  # use main O for consistency
            pE = ylp(s, "PE:gray"); pT = np.mean([ylp(s, f"PT{k}:gray") for k in range(3)])
            has = 1.0
        else:
            pE = pT = lo; has = 0.0
        X.append(dict(lo=lo, lN=lN, agree=agree, naive=lo - pE, did=pT - pE, art=lo - pT,
                      gdid=gT - gE, gart=lo - gT, has=has))
        y.append(r["O"]["c"]); q.append(qid)
    return X, np.array(y), q


SEL = {"MSP": ["lo"], "+Blind": ["lo", "lN", "agree"], "+Naive": ["lo", "naive"],
       "+Twin": ["lo", "did", "art"], "+Twin+Blind": ["lo", "did", "art", "lN", "agree"],
       "Oracle(GT)": ["lo", "gdid", "gart"]}


def mat(X, keys):
    return np.array([[x[k] for k in keys] for x in X], float)


def aurc(conf, correct):
    o = np.argsort(-conf)
    c = correct[o]
    risk = 1 - np.cumsum(c) / np.arange(1, len(c) + 1)
    return float(risk.mean())


def sel_acc(conf, correct, cov):
    o = np.argsort(-conf)
    k = max(1, int(round(cov * len(o))))
    return float(correct[o[:k]].mean())


def metrics(conf, y):
    out = dict(aurc=aurc(conf, y), auroc=float(roc_auc_score(1 - y, -conf)) if 0 < y.mean() < 1 else float("nan"),
               acc50=sel_acc(conf, y, .5), acc80=sel_acc(conf, y, .8), acc=float(y.mean()))
    # bootstrap CI on AURC
    bs = []
    for _ in range(300):
        i = RNG.integers(0, len(y), len(y))
        bs.append(aurc(conf[i], y[i]))
    out["aurc_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return out


if __name__ == "__main__":
    OUT = {}
    for mdir in sorted(glob.glob(f"{RES_P}/*")):
        m = os.path.basename(mdir)
        dv, ds = load(m, "gqa_dev", "main"), load(m, "gqa_eval", "main")
        dvs, dss = load(m, "gqa_dev", "self"), load(m, "gqa_eval", "self")
        if not (dv and ds and dvs and dss):
            continue
        Xd, yd, _ = feats(dv, dvs)
        Xe, ye, _ = feats(ds, dss)
        keep_d = np.array([x["has"] for x in Xd]) > 0
        keep_e = np.array([x["has"] for x in Xe]) > 0
        res = {"n_test": int(keep_e.sum()), "n_dev": int(keep_d.sum())}
        pp, pps = load(m, "pope_eval", "main"), load(m, "pope_eval", "self")
        if pp and pps:
            Xp, yp, _ = feats(pp, pps)
            keep_p = np.array([x["has"] for x in Xp]) > 0
        for name, keys in SEL.items():
            A = mat(Xd, keys)[keep_d]
            mu, sd = A.mean(0), A.std(0) + 1e-6
            clf = LogisticRegression(C=1.0, max_iter=1000).fit((A - mu) / sd, yd[keep_d])
            conf = clf.decision_function((mat(Xe, keys)[keep_e] - mu) / sd)
            res[name] = metrics(conf, ye[keep_e])
            res[name]["coef"] = clf.coef_[0].round(3).tolist()
            if pp and pps:
                cp = clf.decision_function((mat(Xp, keys)[keep_p] - mu) / sd)
                res[name + "|pope"] = metrics(cp, yp[keep_p])
        OUT[m] = res
        print(m, " ".join(f"{k}:{v['aurc']:.4f}" for k, v in res.items() if isinstance(v, dict) and "|" not in k))
    os.makedirs(f"{RES}/analysis", exist_ok=True)
    json.dump(OUT, open(f"{RES}/analysis/selective.json", "w"), indent=1)
