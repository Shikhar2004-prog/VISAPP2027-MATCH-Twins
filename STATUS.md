# Status (2026-11-13 06:01 UTC)

**Jobs:** 8 finished (0 failed), 5 running, 60 queued.

Running now:

- `python 04_match.py qwen25vl3b match --steps 1500 --gc 1`
- `python 03_probe.py llavaov7b pope_eval main --bs 8`
- `python 03_probe.py smolvlm2b pope_eval main`
- `bash eval_adapter.sh qwen25vl3b sft ops`
- `python 03_probe.py qwen3vl8b pope_eval main --bs 8`

## Training (Qwen2.5-VL-3B, LoRA)

| variant | step | answer CE | twin CE | DiD (nats) |
|---|---|---|---|---|
| qwen25vl3b_match (training) | 1176 | 1.554 | 1.341 | 5.89 |
| qwen25vl3b_sft (done) | 1500 | 1.371 | nan | nan |

## Evidence-contingent accuracy (evidence-necessary items, gray masks; partial runs included)

| model | dataset | n | acc | ECA (twin) | naive ECA | fragile | evidence share of p(gold) | artifact |
|---|---|---|---|---|---|---|---|---|
| llavaov7b | pope_eval | 362 | 0.903 | 0.439 | 0.445 | 0.006 | 0.397 | 0.003 |
| qwen25vl3b+sft | gqa_eval | 602 | 0.621 | 0.223 | 0.231 | 0.015 | 0.216 | 0.001 |
| qwen25vl3b | pope_eval | 914 | 0.836 | 0.472 | 0.480 | 0.011 | 0.441 | -0.016 |
| qwen25vl7b | pope_eval | 914 | 0.829 | 0.508 | 0.513 | 0.005 | 0.461 | -0.004 |
| qwen2vl2b | pope_eval | 914 | 0.818 | 0.455 | 0.469 | 0.016 | 0.409 | 0.000 |
| qwen3vl8b | pope_eval | 262 | 0.901 | 0.374 | 0.385 | 0.011 | 0.377 | -0.002 |
| smolvlm2b | pope_eval | 773 | 0.660 | 0.408 | 0.486 | 0.085 | 0.269 | 0.066 |

## POPE yes-items: answer flips among originally-correct items

| model | flip when evidence masked | flip when twin masked | twin-induced false 'yes' on no-items |
|---|---|---|---|
| llavaov7b | 0.492 | 0.009 | 0.018 |
| qwen25vl3b | 0.575 | 0.017 | 0.039 |
| qwen25vl7b | 0.619 | 0.008 | 0.012 |
| qwen2vl2b | 0.574 | 0.024 | 0.017 |
| qwen3vl8b | 0.428 | 0.011 | 0.015 |
| smolvlm2b | 0.737 | 0.142 | 0.003 |

## Operator study (log-likelihood drop, nats)

| model/dataset | op | naive drop | twin DiD | artifact |
|---|---|---|---|---|
| qwen25vl3b|pope_eval | gray | 1.321 | 1.367 | -0.046 |
| qwen25vl3b|pope_eval | black | 1.008 | 1.040 | -0.031 |
| qwen25vl3b|pope_eval | blur | 1.212 | 1.226 | -0.014 |
| qwen25vl3b|pope_eval | noise | 1.199 | 1.218 | -0.019 |
| qwen25vl3b|pope_eval | inpaint | 1.645 | 1.651 | -0.006 |

