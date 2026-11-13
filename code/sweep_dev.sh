#!/bin/bash
# train one MATCH config and evaluate it on the DEV split only (model selection without test labels)
# usage: sweep_dev.sh TAG MARGIN LD LT
M=qwen25vl3b; T=$1
python 04_match.py $M match --steps 1500 --gc 1 --margin $2 --ld $3 --lt $4 --tag _$T
python 03_probe.py $M gqa_dev main --adapter /storage/shikhar/visapp_pos/ckpt/${M}_match_$T --tag match_$T
