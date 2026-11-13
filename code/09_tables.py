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
    ms = [m for m in NAMES if f"{m}|pope_eval" in O][:3]
    if not ms:
        open(f"{T}/ops.tex", "w").write(""); return
    ops = ["gray", "black", "blur", "noise", "inpaint"]
    head = " & ".join(f"\\multicolumn{{3}}{{c}}{{{NAMES[m]}}}" for m in ms)
    cm = "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(ms)))
    sub = " & ".join(["$D$ & $\\hat\\Delta$ & flip$_T$"] * len(ms))
    rows = []
    for op in ops:
        cells = []
        for m in ms:
            v = O[f"{m}|pope_eval"][op]
            cells += [f"{v['naive'][0]:.2f}", f"{v['did'][0]:.2f}", f3(v['flipT'][0])]
        prior = f3(O[f"{ms[0]}|pope_eval"][op]["prior"][0])
        rows.append(f"\\textsc{{{op}}} & " + " & ".join(cells) + f" & {prior} \\\\")
    n = O[f"{ms[0]}|pope_eval"]["gray"]["n"]
    s = ("\\begin{table}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{2.4pt}\n"
         f"\\caption{{Operator study on POPE-Evidence yes-items ($n={n}$). $D$: naive drop, $\\hat\\Delta$: twin DiD (nats); "
         "flip$_T$: correct answers lost under a twin; prior: $p(\\text{yes})$ of the first model for a fully masked image.}\n\\label{tab:ops}\n"
         "\\begin{tabular}{l" + "ccc" * len(ms) + "c}\n\\toprule\n"
         f" & {head} & \\\\\n{cm}\n"
         f"Op. & {sub} & prior \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(f"{T}/ops.tex", "w").write(s)


def main_table():
    """one row per model: GQA (acc, ECA, share) | POPE (acc, ECA, flip_E, flip_T)"""
    E, P = J("eca"), J("pope")
    rows = []
    for m in NAMES:
        g = E.get(f"{m}|gqa_eval|nec"); p = E.get(f"{m}|pope_eval|nec"); pp = P.get(m)
        if not (g or p):
            continue
        cell = lambda d, k: f3(d[k][0]) if d else "--"
        gs = f"{d_:.0f}\\%" if False else (f"{g['eca_share'] * 100:.0f}\\%" if g else "--")
        ps = f"{p['eca_share'] * 100:.0f}\\%" if p else "--"
        star = lambda d: "" if (d is None or d["n"] >= 0.95 * {"g": 2418, "p": 914}["g" if d is g else "p"]) else "$^\\dagger$"
        rows.append(f"{NAMES[m]} & {cell(g, 'acc')} & {cell(g, 'eca')}{star(g)} & {gs} & {cell(p, 'acc')} & {cell(p, 'eca')}{star(p)} & {ps} & "
                    f"{f3(pp['flip_evid'][0]) if pp else '--'} & {f3(pp['flip_twin'][0]) if pp else '--'} \\\\")
    s = ("\\begin{table*}[t]\n\\centering\\small\\setlength{\\tabcolsep}{5pt}\n"
         "\\caption{Accuracy versus evidence use on evidence-necessary items (\\textsc{gray} masks). ECA counts answers that are correct, survive the twin "
         "and fail without the evidence; share = ECA/accuracy. flip$_E$/flip$_T$: fraction of correct POPE \\emph{yes} answers lost when the "
         "evidence / a twin is masked. $^\\dagger$ partial run.}\n\\label{tab:main}\n"
         "\\begin{tabular}{l ccc ccc cc}\n\\toprule\n"
         " & \\multicolumn{3}{c}{GQA-Evidence} & \\multicolumn{5}{c}{POPE-Evidence} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-9}\n"
         "Model & Acc & ECA & share & Acc & ECA & share & flip$_E$ & flip$_T$ \\\\\n\\midrule\n"
         + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    open(f"{T}/main.tex", "w").write(s)


if __name__ == "__main__":
    pope_table(); ops_table(); main_table()
    print("tables ->", os.listdir(T))
