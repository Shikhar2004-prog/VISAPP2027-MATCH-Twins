# Status (2026-11-13 12:10 UTC)

**Jobs:** 27 finished (1 failed), 8 running, 51 queued.

Running now:

- `bash eval_adapter.sh qwen25vl3b cfunk ops`
- `python 03_probe.py qwen3vl8b pope_eval ops --n 800 --bs 8`
- `python 03_probe.py qwen2vl2b gqa_eval main`
- `python 03_probe.py internvl3_2b gqa_eval main`
- `python 03_probe.py qwen25vl3b pope_full plain --bs 16`
- `bash sweep_dev.sh m2d5t5 2.0 0.5 0.5`
- `python 03_probe.py qwen25vl3b gqa_testdev plain --bs 16`
- `python 03_probe.py internvl3_8b gqa_eval self --bs 8`

Failed:
- `11-13 12:09 END(0) gpu4: python 03_probe.py qwen25vl7b gqa_dev self --bs 8  [Traceback in log]`

## Training (Qwen2.5-VL-3B, LoRA)

| variant | step | answer CE | twin CE | DiD (nats) |
|---|---|---|---|---|
| qwen25vl3b_cfunk (done) | 1500 | 0.483 | nan | nan |
| qwen25vl3b_match_m2d25t1 (done) | 1500 | 0.462 | 0.459 | 1.40 |
| qwen25vl3b_match_m2d5t5 (training) | 151 | 2.955 | 3.084 | 1.06 |
| qwen25vl3b_match_v0 (done) | 1500 | 1.244 | 1.595 | 4.55 |
| qwen25vl3b_sft_v0 (done) | 1500 | 1.371 | nan | nan |

## Evidence-contingent accuracy (evidence-necessary items, gray masks; partial runs included)

| model | dataset | n | acc | ECA (twin) | naive ECA | fragile | evidence share of p(gold) | artifact |
|---|---|---|---|---|---|---|---|---|
| internvl3_2b | gqa_eval | 1000 | 0.657 | 0.271 | 0.291 | 0.024 | 0.222 | 0.004 |
| internvl3_2b | pope_eval | 529 | 0.892 | 0.408 | 0.418 | 0.011 | 0.404 | -0.005 |
| internvl3_8b | pope_eval | 914 | 0.949 | 0.329 | 0.334 | 0.004 | 0.324 | -0.001 |
| llavaov7b | pope_eval | 914 | 0.889 | 0.417 | 0.420 | 0.003 | 0.384 | -0.001 |
| qwen25vl3b+cfunk | gqa_eval | 886 | 0.630 | 0.365 | 0.552 | 0.203 | 0.324 | 0.179 |
| qwen25vl3b | gqa_eval | 2418 | 0.672 | 0.276 | 0.299 | 0.029 | 0.225 | 0.010 |
| qwen25vl3b | pope_eval | 914 | 0.836 | 0.472 | 0.480 | 0.011 | 0.441 | -0.016 |
| qwen25vl7b | gqa_eval | 2418 | 0.670 | 0.294 | 0.310 | 0.020 | 0.257 | 0.006 |
| qwen25vl7b | pope_eval | 914 | 0.829 | 0.508 | 0.513 | 0.005 | 0.461 | -0.004 |
| qwen2vl2b | gqa_eval | 684 | 0.659 | 0.278 | 0.289 | 0.015 | 0.233 | 0.000 |
| qwen2vl2b | pope_eval | 914 | 0.818 | 0.455 | 0.469 | 0.016 | 0.409 | 0.000 |
| qwen3vl4b | pope_eval | 914 | 0.902 | 0.432 | 0.437 | 0.008 | 0.423 | -0.003 |
| qwen3vl8b | pope_eval | 914 | 0.898 | 0.405 | 0.412 | 0.009 | 0.397 | -0.005 |
| smolvlm2b | pope_eval | 914 | 0.674 | 0.411 | 0.491 | 0.088 | 0.272 | 0.067 |

## POPE yes-items: answer flips among originally-correct items

| model | flip when evidence masked | flip when twin masked | twin-induced false 'yes' on no-items |
|---|---|---|---|
| internvl3_2b | 0.468 | 0.016 | 0.032 |
| internvl3_8b | 0.352 | 0.005 | 0.022 |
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
| qwen25vl3b|gqa_eval | gray | 1.280 | 1.276 | 0.004 |
| qwen25vl3b|gqa_eval | black | 1.315 | 1.301 | 0.014 |
| qwen25vl3b|gqa_eval | blur | 1.181 | 1.176 | 0.005 |
| qwen25vl3b|gqa_eval | noise | 1.300 | 1.274 | 0.025 |
| qwen25vl3b|gqa_eval | inpaint | 1.217 | 1.213 | 0.004 |
| qwen25vl3b|pope_eval | gray | 1.321 | 1.367 | -0.046 |
| qwen25vl3b|pope_eval | black | 1.008 | 1.040 | -0.031 |
| qwen25vl3b|pope_eval | blur | 1.212 | 1.226 | -0.014 |
| qwen25vl3b|pope_eval | noise | 1.199 | 1.218 | -0.019 |
| qwen25vl3b|pope_eval | inpaint | 1.645 | 1.651 | -0.006 |
| qwen3vl8b|pope_eval | gray | 2.365 | 2.380 | -0.015 |
| qwen3vl8b|pope_eval | black | 2.156 | 2.210 | -0.055 |
| qwen3vl8b|pope_eval | blur | 2.364 | 2.373 | -0.009 |
| qwen3vl8b|pope_eval | noise | 2.503 | 2.577 | -0.074 |
| qwen3vl8b|pope_eval | inpaint | 3.218 | 3.244 | -0.026 |
| smolvlm2b|pope_eval | gray | 0.893 | 0.761 | 0.132 |
| smolvlm2b|pope_eval | black | 0.767 | 0.621 | 0.147 |
| smolvlm2b|pope_eval | blur | 0.738 | 0.693 | 0.045 |
| smolvlm2b|pope_eval | noise | 0.900 | 0.783 | 0.117 |
| smolvlm2b|pope_eval | inpaint | 0.869 | 0.846 | 0.023 |

