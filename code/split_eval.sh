#!/bin/bash
# Fan out the evaluation of a trained adapter over the least-loaded queues (runs right after training,
# so the adapter exists; each probe resumes safely). usage: split_eval.sh MODEL VARIANT [ops]
M=$1; V=$2; A=/storage/shikhar/visapp_pos/ckpt/${M}_${V}; T="--adapter $A --tag $V"
JOBS=("python 03_probe.py $M gqa_eval main $T" "python 03_probe.py $M pope_eval main $T"
      "python 03_probe.py $M gqa_testdev plain $T --bs 16" "python 03_probe.py $M pope_full plain $T --bs 16")
[ "$3" = "ops" ] && JOBS+=("python 03_probe.py $M gqa_eval ops --n 600 $T" "python 03_probe.py $M pope_eval ops --n 600 $T")
cd /storage/shikhar/visapp_pos/queue
for J in "${JOBS[@]}"; do
  Q=$(for f in gpu4*.txt gpu6x*.txt gpu7x*.txt; do echo "$(grep -c . $f) $f"; done | sort -n | head -1 | cut -d' ' -f2)
  flock $Q.lock bash -c "echo '$J' >> $Q"
  echo "queued on $Q: $J"
done
