# Status (2026-11-13 10:24 UTC)

**Jobs:** 21 finished (0 failed), 4 running, 61 queued.

Running now:

- `python 04_match.py qwen25vl3b cfunk --steps 1500 --gc 1`
- `bash sweep_dev.sh m2d25t1 2.0 0.25 1.0`
- `python 03_probe.py qwen25vl3b gqa_eval ops --n 600`
- `python 03_probe.py smolvlm2b pope_eval ops --n 800`

## Training (Qwen2.5-VL-3B, LoRA)

| variant | step | answer CE | twin CE | DiD (nats) |
|---|---|---|---|---|
| qwen25vl3b_cfunk (training) | 1226 | 0.381 | nan | nan |
| qwen25vl3b_match_m2d25t1 (training) | 1201 | 1.087 | 1.071 | 1.80 |
| qwen25vl3b_match_v0 (done) | 1500 | 1.244 | 1.595 | 4.55 |
| qwen25vl3b_sft_v0 (done) | 1500 | 1.371 | nan | nan |

## Evidence-contingent accuracy (evidence-necessary items, gray masks; partial runs included)

| model | dataset | n | acc | ECA (twin) | naive ECA | fragile | evidence share of p(gold) | artifact |
|---|---|---|---|---|---|---|---|---|
| internvl3_8b | pope_eval | 175 | 0.960 | 0.320 | 0.326 | 0.006 | 0.332 | -0.002 |
| llavaov7b | pope_eval | 914 | 0.889 | 0.417 | 0.420 | 0.003 | 0.384 | -0.001 |
| qwen25vl3b | gqa_eval | 2418 | 0.672 | 0.276 | 0.299 | 0.029 | 0.225 | 0.010 |
| qwen25vl3b | pope_eval | 914 | 0.836 | 0.472 | 0.480 | 0.011 | 0.441 | -0.016 |
| qwen25vl7b | gqa_eval | 2418 | 0.670 | 0.294 | 0.310 | 0.020 | 0.257 | 0.006 |
| qwen25vl7b | pope_eval | 914 | 0.829 | 0.508 | 0.513 | 0.005 | 0.461 | -0.004 |
| qwen2vl2b | pope_eval | 914 | 0.818 | 0.455 | 0.469 | 0.016 | 0.409 | 0.000 |
| qwen3vl4b | pope_eval | 914 | 0.902 | 0.432 | 0.437 | 0.008 | 0.423 | -0.003 |
| qwen3vl8b | pope_eval | 914 | 0.898 | 0.405 | 0.412 | 0.009 | 0.397 | -0.005 |
| smolvlm2b | pope_eval | 914 | 0.674 | 0.411 | 0.491 | 0.088 | 0.272 | 0.067 |

## POPE yes-items: answer flips among originally-correct items

| model | flip when evidence masked | flip when twin masked | twin-induced false 'yes' on no-items |
|---|---|---|---|
| internvl3_8b | 0.339 | 0.008 | 0.042 |
| llavaov7b | 0.472 | 0.006 | 0.011 |
| qwen25vl3b | 0.575 | 0.017 | 0.039 |
| qwen25vl7b | 0.619 | 0.008 | 0.012 |
| qwen2vl2b | 0.574 | 0.024 | 0.017 |
| qwen3vl4b | 0.484 | 0.012 | 0.012 |
| qwen3vl8b | 0.459 | 0.010 | 0.013 |
| smolvlm2b | 0.729 | 0.140 | 0.003 |

## Operator study (log-likelihood drop, nats)

| model/dataset | op | naive drop | twin DiD | artifact |
|---|---|---|---|---|
| qwen25vl3b|gqa_eval | gray | 1.421 | 1.418 | 0.004 |
| qwen25vl3b|gqa_eval | black | 1.390 | 1.373 | 0.017 |
| qwen25vl3b|gqa_eval | blur | 1.292 | 1.306 | -0.015 |
| qwen25vl3b|gqa_eval | noise | 1.381 | 1.342 | 0.039 |
| qwen25vl3b|gqa_eval | inpaint | 1.203 | 1.194 | 0.009 |
| qwen25vl3b|pope_eval | gray | 1.321 | 1.367 | -0.046 |
| qwen25vl3b|pope_eval | black | 1.008 | 1.040 | -0.031 |
| qwen25vl3b|pope_eval | blur | 1.212 | 1.226 | -0.014 |
| qwen25vl3b|pope_eval | noise | 1.199 | 1.218 | -0.019 |
| qwen25vl3b|pope_eval | inpaint | 1.645 | 1.651 | -0.006 |

