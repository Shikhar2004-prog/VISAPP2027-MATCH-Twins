#!/bin/bash
# evaluate a trained adapter: eval_adapter.sh MODEL VARIANT [ops]
M=$1; V=$2; A=/storage/shikhar/visapp_pos/ckpt/${M}_${V}
python 03_probe.py $M gqa_eval main --adapter $A --tag $V
python 03_probe.py $M pope_eval main --adapter $A --tag $V
python 03_probe.py $M gqa_testdev plain --adapter $A --tag $V --bs 16
python 03_probe.py $M pope_full plain --adapter $A --tag $V --bs 16
if [ "$3" = "ops" ]; then python 03_probe.py $M gqa_eval ops --n 600 --adapter $A --tag $V; python 03_probe.py $M pope_eval ops --n 600 --adapter $A --tag $V; fi
