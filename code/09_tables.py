"""LaTeX tables for the paper, generated only from results/analysis/*.json."""
import json, os
from common import *

A = f"{RES}/analysis"
T = f"{ROOT}/paper/tables"
os.makedirs(T, exist_ok=True)
NAMES = {"smolvlm2b": "SmolVLM2-2B", "qwen2vl2b": "Qwen2-VL-2B", "internvl3_2b": "InternVL3-2B",
         "qwen25vl3b": "Qwen2.5-VL-3B", "qwen3vl4b": "Qwen3-VL-4B", "qwen25vl7b": "Qwen2.5-VL-7B",
         "llavaov7b": "LLaVA-OV-7B", "internvl3_8b": "InternVL3-8B", "qwen3vl8b": "Qwen3-VL-8B"}
J = lambda n: json.load(open(f"{A}/{n}.json")) if os.path.exists(f"{A}/{n}.json") else {}
f3 = lambda x: f"{x:.3f}".replace("0.", ".", 1) if x >= 0 else f"$-${abs(x):.3f}".replace("0.", ".", 1)


def pope_table():
    E, P = J("eca"), J("pope")
    rows = []
    for m in NAMES:
        k = f"{m}|pope_eval|nec"
        if k not in E or m not in P:
            continue
        e, p = E[k], P[m]
        rows.append(f"{NAMES[m]} & {e['n']} & {f3(e['acc'][0])} & {f3(p['flip_evid'][0])} & {f3(p['flip_twin'][0])} & "
                    f"{f3(e['naive_eca'][0])} & {f3(e['eca'][0])} & {f3(e['fragile'][0])} \\\\")
    s = ("\\begin{table}[t]\n\\centering\\small\\setlength{\\tabcolsep}{3pt}\n"
         "\\caption{POPE-Evidence, \\textsc{gray} masks (yes items). Flip rates are among originally correct items. "
         "\\textbf{Preliminary: some runs are partial.}}\n\\label{tab:pope}\n"
         "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
         "Model & $n$ & Acc & flip$_E$ & flip$_T$ & naive & ECA & frag. \\\\\n\\midrule\n"
         + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(f"{T}/pope.tex", "w").write(s)


def ops_table():
    O = J("ops")
    k = "qwen25vl3b|pope_eval"
    if k not in O:
        open(f"{T}/ops.tex", "w").write("")
        return
    v = O[k]
    rows = [f"\\textsc{{{op}}} & {v[op]['naive'][0]:.2f} & {v[op]['did'][0]:.2f} & {v[op]['art'][0]:+.3f} & "
            f"{f3(v[op]['flipE'][0])} & {f3(v[op]['flipT'][0])} & {f3(v[op]['prior'][0])} \\\\" for op in
            ["gray", "black", "blur", "noise", "inpaint"]]
    s = ("\\begin{table}[t]\n\\centering\\small\\setlength{\\tabcolsep}{3.5pt}\n"
         f"\\caption{{Operator study, Qwen2.5-VL-3B on POPE-Evidence ($n={v['gray']['n']}$). Drops in nats; "
         "prior = $p(\\text{yes})$ for a fully masked image.}\n\\label{tab:ops}\n"
         "\\begin{tabular}{lrrrrrr}\n\\toprule\n"
         "Operator & naive $D$ & twin $\\hat\\Delta$ & artifact & flip$_E$ & flip$_T$ & prior \\\\\n\\midrule\n"
         + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(f"{T}/ops.tex", "w").write(s)


if __name__ == "__main__":
    pope_table(); ops_table()
    print("tables ->", os.listdir(T))
