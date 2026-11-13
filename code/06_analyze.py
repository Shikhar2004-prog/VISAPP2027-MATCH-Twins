"""Counterfactual-evidence analysis of probe results (all models found under results/probe).

Outputs results/analysis/*.json consumed by tables/figures:
  decomp.json   : telescoping decomposition  p_O = prior + context + evidence(DiD) + artifact
  eca.json      : hard decomposition of accuracy (grounded / shortcut / fragile / wrong) and ECA vs naive
  ops.json      : naive drop vs twin-DiD under 5 masking operators (operator invariance test)
  pope.json     : flip rates on POPE yes items; artifact-induced hallucination on POPE no items
  bytype.json   : per GQA structural / semantic type
All CIs: 1000x item bootstrap (seeded).
"""
import json, os, glob, math, collections, numpy as np
from common import *

B = 1000
RNG = np.random.default_rng(0)
OUT = f"{RES}/analysis"
os.makedirs(OUT, exist_ok=True)
META = {d: {r["qid"]: r for r in load_jsonl(f"{PROC}/{d}.jsonl")} for d in ["gqa_eval", "gqa_dev", "pope_eval"]}


def boot(x, f=np.mean):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float("nan")] * 3
    idx = RNG.integers(0, len(x), (B, len(x)))
    bs = np.array([f(x[i]) for i in idx]) if f is not np.mean else x[idx].mean(1)
    return [float(f(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def load(model, ds, cs):
    p = f"{RES}/probe/{model}/{ds}.{cs}.jsonl"
    if not os.path.exists(p):
        return None
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p)}


def necessary(meta):
    """items for which removing the evidence must remove support for the gold answer."""
    return meta["answer"].lower() != "no"


def ylogp(r, cond):
    """log p(y_O | cond): y_O = greedy answer on original."""
    c = r[cond]
    return c["lg"] if r["O"]["c"] else (c["ly"] if c["ly"] is not None else c["lg"])


def decomp(rows, op="gray", tw=("T0", "T1", "T2")):
    P = lambda r, c: math.exp(r[c]["lg"])
    pO = np.array([P(r, "O") for r in rows])
    pB = np.array([P(r, f"B:{op}") for r in rows])
    pE = np.array([P(r, f"E:{op}") for r in rows])
    pT = np.array([np.mean([P(r, f"{t}:{op}") for t in tw]) for r in rows])
    pN = np.array([P(r, "N") for r in rows]) if "N" in rows[0] else None
    d = dict(n=len(rows), pO=boot(pO), prior=boot(pB), context=boot(pE - pB),
             evidence=boot(pT - pE), artifact=boot(pO - pT), naive=boot(pO - pE))
    if pN is not None:
        d["prior_text"] = boot(pN)
    # log-space DiD (unbounded, used for estimator analysis)
    lO = np.array([r["O"]["lg"] for r in rows]); lE = np.array([r[f"E:{op}"]["lg"] for r in rows])
    lT = np.array([np.mean([r[f"{t}:{op}"]["lg"] for t in tw]) for r in rows])
    d["log_naive"] = boot(lO - lE); d["log_did"] = boot(lT - lE); d["log_art"] = boot(lO - lT)
    return d


def hard(rows, op="gray", blind="N"):
    cO = np.array([r["O"]["c"] for r in rows])
    cE = np.array([r[f"E:{op}"]["c"] for r in rows])
    cT = np.array([np.mean([r[f"T{k}:{op}"]["c"] for k in range(3)]) >= 0.5 for r in rows]).astype(int)
    cB = np.array([r[blind]["c"] for r in rows])
    grounded = cO * cT * (1 - cE)
    shortcut = cO * cT * cE
    fragile = cO * (1 - cT)
    return dict(n=len(rows), acc=boot(cO), eca=boot(grounded), shortcut=boot(shortcut), fragile=boot(fragile),
                naive_eca=boot(cO * (1 - cE)), blind_acc=boot(cB), blind_correct_and_shortcut=boot(cO * cB * cE),
                eca_share=float(grounded.sum() / max(1, cO.sum())),
                naive_share=float((cO * (1 - cE)).sum() / max(1, cO.sum())))


def models():
    return sorted(os.path.basename(p) for p in glob.glob(f"{RES}/probe/*") if os.path.isdir(p))


if __name__ == "__main__":
    DEC, ECA, OPS, POPE, BYT = {}, {}, {}, {}, {}
    for m in models():
        for ds in ["gqa_eval", "pope_eval"]:
            R = load(m, ds, "main")
            if not R:
                continue
            meta = META[ds]
            rows = [r for q, r in R.items() if q in meta]
            nec = [r for r in rows if necessary(meta[r["qid"]])]
            DEC[f"{m}|{ds}|all"] = decomp(rows)
            DEC[f"{m}|{ds}|nec"] = decomp(nec)
            ECA[f"{m}|{ds}|nec"] = hard(nec)
            ECA[f"{m}|{ds}|all"] = hard(rows)
            if ds == "gqa_eval":
                for key in ["structural", "semantic"]:
                    grp = collections.defaultdict(list)
                    for r in nec:
                        grp[meta[r["qid"]][key]].append(r)
                    for g, rr in grp.items():
                        if len(rr) >= 40:
                            BYT[f"{m}|{key}|{g}"] = dict(hard=hard(rr), dec=decomp(rr))
                # area bins
                for lo, hi in [(0, .04), (.04, .1), (.1, .2), (.2, .41)]:
                    rr = [r for r in nec if lo <= meta[r["qid"]]["area"] < hi]
                    BYT[f"{m}|area|{lo}-{hi}"] = dict(hard=hard(rr), dec=decomp(rr))
            if ds == "pope_eval":
                yes = [r for r in rows if meta[r["qid"]]["answer"] == "yes" and r["O"]["c"]]
                no = [r for r in rows if meta[r["qid"]]["answer"] == "no" and r["O"]["c"]]
                flipE = np.array([norm(r["E:gray"]["pred"]).startswith("no") for r in yes], float)
                flipT = np.array([np.mean([norm(r[f"T{k}:gray"]["pred"]).startswith("no") for k in range(3)]) for r in yes])
                halO = np.array([1 - r["O"]["c"] for r in rows if meta[r["qid"]]["answer"] == "no"], float)
                halT = np.array([np.mean([norm(r[f"T{k}:gray"]["pred"]).startswith("yes") for k in range(3)]) for r in no])
                halE = np.array([norm(r["E:gray"]["pred"]).startswith("yes") for r in no], float)
                POPE[m] = dict(n_yes=len(yes), n_no=len(no), flip_evid=boot(flipE), flip_twin=boot(flipT),
                               flip_did=boot(flipE - flipT), hall_orig=boot(halO), hall_twin=boot(halT),
                               hall_pseudoE=boot(halE), acc=boot([r["O"]["c"] for r in rows]))
        # operator invariance (both datasets)
        for ds in ["gqa_eval", "pope_eval"]:
            R = load(m, ds, "ops"); R0 = load(m, ds, "main")
            if not (R and R0):
                continue
            rows = [dict(R0[q], **R[q]) for q in R if q in R0 and necessary(META[ds][q])]
            res = {}
            for op in ["gray", "black", "blur", "noise", "inpaint"]:
                lO = np.array([r["O"]["lg"] for r in rows]); lE = np.array([r[f"E:{op}"]["lg"] for r in rows])
                lT = np.array([np.mean([r[f"T{k}:{op}"]["lg"] for k in range(3)]) for r in rows])
                cO = np.array([r["O"]["c"] for r in rows]); cE = np.array([r[f"E:{op}"]["c"] for r in rows])
                cT = np.array([np.mean([r[f"T{k}:{op}"]["c"] for k in range(3)]) for r in rows])
                ok = cO == 1
                res[op] = dict(naive=boot(lO - lE), did=boot(lT - lE), art=boot(lO - lT),
                               flipE=boot(1 - cE[ok]), flipT=boot(1 - cT[ok]), flipDiD=boot(cT[ok] - cE[ok]),
                               prior=boot([math.exp(r[f"B:{op}"]["lg"]) for r in rows]),
                               dec=decomp(rows, op), n=len(rows))
            nv = [res[o]["naive"][0] for o in res]; dd = [res[o]["did"][0] for o in res]
            fe = [res[o]["flipE"][0] for o in res]; fd = [res[o]["flipDiD"][0] for o in res]
            res["dispersion"] = dict(naive_sd=float(np.std(nv)), did_sd=float(np.std(dd)),
                                     naive_range=float(max(nv) - min(nv)), did_range=float(max(dd) - min(dd)),
                                     flipE_range=float(max(fe) - min(fe)), flipDiD_range=float(max(fd) - min(fd)))
            OPS[f"{m}|{ds}"] = res
    # Corollary 1(ii): cross-model consistency of operator ratios, DiD vs naive
    RAT = {}
    for ds in ["gqa_eval", "pope_eval"]:
        ms = [k for k in OPS if k.endswith("|" + ds) and "+" not in k]
        if len(ms) < 2:
            continue
        ops_ = ["black", "blur", "noise", "inpaint"]
        out = {}
        for est in ["naive", "did"]:
            L = np.array([[math.log(max(1e-6, OPS[k][o][est][0]) / max(1e-6, OPS[k]["gray"][est][0])) for o in ops_] for k in ms])
            out[est] = dict(per_model={k.split("|")[0]: dict(zip(ops_, np.exp(L[i]).round(3).tolist())) for i, k in enumerate(ms)},
                            mean_sd_logratio=float(L.std(0).mean()))
        # artifact per operator per model
        out["artifact"] = {k.split("|")[0]: {o: OPS[k][o]["art"][0] for o in ["gray"] + ops_} for k in ms}
        RAT[ds] = out
    json.dump(RAT, open(f"{OUT}/ratios.json", "w"), indent=1)
    for ds, v in RAT.items():
        print(ds, "cross-model SD of log(op/gray) ratios: naive %.3f vs DiD %.3f" % (v["naive"]["mean_sd_logratio"], v["did"]["mean_sd_logratio"]))
    for n, o in [("decomp", DEC), ("eca", ECA), ("ops", OPS), ("pope", POPE), ("bytype", BYT)]:
        json.dump(o, open(f"{OUT}/{n}.json", "w"), indent=1)
    # console summary
    print(f"{'model':16s} {'ds':9s} acc   ECA   naiveECA  frag  | prior ctx  evid  art")
    for k, v in ECA.items():
        m, ds, s = k.split("|")
        if s != "nec":
            continue
        d = DEC[k]
        print(f"{m:16s} {ds:9s} {v['acc'][0]:.3f} {v['eca'][0]:.3f} {v['naive_eca'][0]:.3f}  {v['fragile'][0]:.3f} |"
              f" {d['prior'][0]:.3f} {d['context'][0]:.3f} {d['evidence'][0]:.3f} {d['artifact'][0]:.3f}")
    for m, v in OPS.items():
        print(m, "ops dispersion", v["dispersion"])
    for m, v in POPE.items():
        print(m, "POPE flipE %.3f flipT %.3f halO %.3f halT %.3f" % (v["flip_evid"][0], v["flip_twin"][0], v["hall_orig"][0], v["hall_twin"][0]))
