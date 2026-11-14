"""Write paper/numbers_auto.tex: LaTeX macros for every training-result number quoted in the text
(regenerated on every sync, so the text always matches results/analysis)."""
import json, os
from common import *

A = f"{RES}/analysis"
E = json.load(open(f"{A}/eca.json")); D = json.load(open(f"{A}/decomp.json"))
AU = json.load(open(f"{A}/ground_audit.json")) if os.path.exists(f"{A}/ground_audit.json") else {}
f3 = lambda x: f"{x:.3f}".replace("0.", ".", 1)
out = []


def std(key, ds):
    p = f"{RES}/probe/{key}/{ds}.plain.jsonl"
    R = [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
    need = 12578 if ds == "gqa_testdev" else 9000
    return f"{100 * sum(r['O']['c'] for r in R) / len(R):.1f}" if len(R) >= need else "--"


for key, mac in [("qwen25vl3b", "Base"), ("qwen25vl3b+sft", "SFT"), ("qwen25vl3b+cfunk", "CFU"),
                 ("qwen25vl3b+naive", "NAIVE"), ("qwen25vl3b+maskaug", "MAUG"), ("qwen25vl3b+match_nt", "MNT"),
                 ("qwen25vl3b+match_m2d5t5", "MHALF"), ("qwen25vl3b+match_m2d1t1", "MATCH")]:
    e = E.get(f"{key}|gqa_eval|nec"); d = D.get(f"{key}|gqa_eval|nec")
    if not e:
        continue
    vals = dict(Acc=f3(e["acc"][0]), ECA=f3(e["eca"][0]), Naive=f3(e["naive_eca"][0]),
                Frag=f"{100 * e['fragile'][0]:.1f}", Art=f3(d["artifact"][0]),
                TD=std(key, "gqa_testdev"), POPE=std(key, "pope_full"), N=str(e["n"]))
    for k, v in vals.items():
        out.append(f"\\newcommand{{\\{mac}{k}}}{{{v}}}")
for key, mac in [("qwen25vl3b+cfunk", "AUcfu")]:
    if key in AU:
        for k, name in [("Conf", "MSP"), ("Naive", "Naive self-drop"), ("Twin", "Self-twin DiD (ours)")]:
            out.append(f"\\newcommand{{\\{mac}{k}}}{{{f3(AU[key][name][0])}}}")
base = [v for m, v in AU.items() if "+" not in m]
if base:
    out.append(f"\\newcommand{{\\AUtwinMin}}{{{f3(min(v['Self-twin DiD (ours)'][0] for v in base))}}}")
    out.append(f"\\newcommand{{\\AUtwinMax}}{{{f3(max(v['Self-twin DiD (ours)'][0] for v in base))}}}")
    out.append(f"\\newcommand{{\\AUconfMin}}{{{f3(min(v['MSP'][0] for v in base))}}}")
    out.append(f"\\newcommand{{\\AUconfMax}}{{{f3(max(v['MSP'][0] for v in base))}}}")
    out.append(f"\\newcommand{{\\AUnModels}}{{{len(base)}}}")
open(f"{ROOT}/paper/numbers_auto.tex", "w").write("\n".join(out) + "\n")
print(len(out), "macros")
