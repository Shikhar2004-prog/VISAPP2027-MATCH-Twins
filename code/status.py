"""Write a markdown progress report (STATUS.md) from logs/ and results/analysis/."""
import json, os, glob, datetime, subprocess
R = "/storage/shikhar/visapp_pos"
out = [f"# Status ({datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M} UTC)\n"]

wl = open(f"{R}/logs/worker.log").read().splitlines() if os.path.exists(f"{R}/logs/worker.log") else []
started = {l.split(": ", 1)[1]: l for l in wl if " START " in l}
ended = {l.split(": ", 1)[1]: l for l in wl if " END(" in l}
# a command is running if its last START comes after its last END (commands can be re-run)
last = {}
for i, l in enumerate(wl):
    if " START " in l or " END(" in l:
        last[l.split(": ", 1)[1]] = "S" if " START " in l else "E"
running = [c for c, v in last.items() if v == "S"]
fails = [l for l in ended.values() if "END(0)" not in l]
import re as _re
for c in ended:
    tag = _re.sub(r"[ /]", "_", c)[:80]
    lp = f"{R}/logs/{tag}.log"
    if os.path.exists(lp) and "Traceback" in open(lp, errors="ignore").read() and ended[c] not in fails:
        fails.append(ended[c] + "  [Traceback in log]")
out.append(f"**Jobs:** {len(ended)} finished ({len(fails)} failed), {len(running)} running, "
           f"{sum(len(open(q).read().split(chr(10))) - 1 for q in glob.glob(f'{R}/queue/*.txt'))} queued.\n")
if running:
    out.append("Running now:\n")
    for c in running:
        out.append(f"- `{c}`")
    out.append("")
if fails:
    out.append("Failed:\n" + "\n".join(f"- `{l}`" for l in fails) + "\n")

out.append("## Training (Qwen2.5-VL-3B, LoRA)\n")
out.append("| variant | step | answer CE | twin CE | DiD (nats) |\n|---|---|---|---|---|")
for d in sorted(glob.glob(f"{R}/ckpt/*/train_log.jsonl")):
    ls = open(d).read().splitlines()
    if not ls:
        continue
    j = json.loads(ls[-1])
    v = d.split("/")[-2]
    done = "done" if os.path.exists(os.path.dirname(d) + "/adapter_model.safetensors") and j["step"] >= 1499 else "training"
    out.append(f"| {v} ({done}) | {j['step'] + 1} | {j['ce']:.3f} | {j.get('ce_twin', float('nan')):.3f} | {j.get('did', float('nan')):.2f} |")
out.append("")

A = f"{R}/results/analysis"
if os.path.exists(f"{A}/eca.json"):
    E = json.load(open(f"{A}/eca.json")); D = json.load(open(f"{A}/decomp.json"))
    out.append("## Evidence-contingent accuracy (evidence-necessary items, gray masks; partial runs included)\n")
    out.append("| model | dataset | n | acc | ECA (twin) | naive ECA | fragile | evidence share of p(gold) | artifact |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for k, v in sorted(E.items()):
        m, ds, s = k.split("|")
        if s != "nec":
            continue
        d = D[k]
        out.append(f"| {m} | {ds} | {v['n']} | {v['acc'][0]:.3f} | {v['eca'][0]:.3f} | {v['naive_eca'][0]:.3f} | "
                   f"{v['fragile'][0]:.3f} | {d['evidence'][0]:.3f} | {d['artifact'][0]:.3f} |")
    out.append("")
if os.path.exists(f"{A}/pope.json"):
    P = json.load(open(f"{A}/pope.json"))
    out.append("## POPE yes-items: answer flips among originally-correct items\n")
    out.append("| model | flip when evidence masked | flip when twin masked | twin-induced false 'yes' on no-items |")
    out.append("|---|---|---|---|")
    for m, v in sorted(P.items()):
        out.append(f"| {m} | {v['flip_evid'][0]:.3f} | {v['flip_twin'][0]:.3f} | {v['hall_twin'][0]:.3f} |")
    out.append("")
if os.path.exists(f"{A}/ops.json"):
    O = json.load(open(f"{A}/ops.json"))
    out.append("## Operator study (log-likelihood drop, nats)\n")
    out.append("| model/dataset | op | naive drop | twin DiD | artifact |\n|---|---|---|---|---|")
    for k, v in O.items():
        for op in ["gray", "black", "blur", "noise", "inpaint"]:
            out.append(f"| {k} | {op} | {v[op]['naive'][0]:.3f} | {v[op]['did'][0]:.3f} | {v[op]['art'][0]:.3f} |")
    out.append("")
print("\n".join(out))
