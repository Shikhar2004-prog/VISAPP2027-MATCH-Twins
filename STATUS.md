# Status (2026-11-13 06:11 UTC)

**Jobs:** 9 finished (0 failed), 5 running, 59 queued.

Running now:

- `python 04_match.py qwen25vl3b match --steps 1500 --gc 1`
- `python 03_probe.py llavaov7b pope_eval main --bs 8`
- `bash eval_adapter.sh qwen25vl3b sft ops`
- `python 03_probe.py qwen3vl8b pope_eval main --bs 8`
- `python 03_probe.py qwen25vl3b gqa_eval main`

## Training (Qwen2.5-VL-3B, LoRA)

| variant | step | answer CE | twin CE | DiD (nats) |
|---|---|---|---|---|
| qwen25vl3b_match (training) | 1251 | 1.618 | 1.631 | 3.99 |
| qwen25vl3b_sft (done) | 1500 | 1.371 | nan | nan |

## Evidence-contingent accuracy (evidence-necessary items, gray masks; partial runs included)

| model | dataset | n | acc | ECA (twin) | naive ECA | fragile | evidence share of p(gold) | artifact |
|---|---|---|---|---|---|---|---|---|
| llavaov7b | pope_eval | 401 | 0.903 | 0.436 | 0.441 | 0.005 | 0.394 | 0.001 |
| qwen25vl3b+sft | gqa_eval | 886 | 0.626 | 0.227 | 0.239 | 0.017 | 0.217 | 0.004 |
| qwen25vl3b | pope_eval | 914 | 0.836 | 0.472 | 0.480 | 0.011 | 0.441 | -0.016 |
| qwen25vl7b | pope_eval | 914 | 0.829 | 0.508 | 0.513 | 0.005 | 0.461 | -0.004 |
| qwen2vl2b | pope_eval | 914 | 0.818 | 0.455 | 0.469 | 0.016 | 0.409 | 0.000 |
| qwen3vl8b | pope_eval | 477 | 0.887 | 0.413 | 0.426 | 0.015 | 0.410 | -0.003 |
| smolvlm2b | pope_eval | 914 | 0.674 | 0.411 | 0.491 | 0.088 | 0.272 | 0.067 |

## POPE yes-items: answer flips among originally-correct items

| model | flip when evidence masked | flip when twin masked | twin-induced false 'yes' on no-items |
|---|---|---|---|
| llavaov7b | 0.489 | 0.008 | 0.016 |
| qwen25vl3b | 0.575 | 0.017 | 0.039 |
| qwen25vl7b | 0.619 | 0.008 | 0.012 |
| qwen2vl2b | 0.574 | 0.024 | 0.017 |
| qwen3vl8b | 0.480 | 0.016 | 0.013 |
| smolvlm2b | 0.729 | 0.140 | 0.003 |

## Operator study (log-likelihood drop, nats)

| model/dataset | op | naive drop | twin DiD | artifact |
|---|---|---|---|---|
| qwen25vl3b|pope_eval | gray | 1.321 | 1.367 | -0.046 |
| qwen25vl3b|pope_eval | black | 1.008 | 1.040 | -0.031 |
| qwen25vl3b|pope_eval | blur | 1.212 | 1.226 | -0.014 |
| qwen25vl3b|pope_eval | noise | 1.199 | 1.218 | -0.019 |
| qwen25vl3b|pope_eval | inpaint | 1.645 | 1.651 | -0.006 |

