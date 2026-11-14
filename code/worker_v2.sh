#!/bin/bash
# persistent GPU worker: pops the first line of queue/gpuN.txt and runs it; idles when empty.
G=$1; Q=/storage/shikhar/visapp_pos/queue/${2:-gpu$G}.txt; L=/storage/shikhar/visapp_pos/logs
cd /storage/shikhar/visapp_pos/code; touch $Q
while true; do
  CMD=$(flock $Q.lock bash -c "head -n1 $Q; sed -i '1d' $Q")
  if [ -z "$CMD" ]; then sleep 30; continue; fi
  TAG="$(echo "$CMD" | tr ' /' '__' | cut -c1-60)_$(echo -n "$CMD" | md5sum | cut -c1-8)"
  echo "$(date '+%m-%d %H:%M') START gpu$G: $CMD" >> $L/worker.log
  CUDA_VISIBLE_DEVICES=$G bash -c "$CMD" > $L/$TAG.log 2>&1; RC=$?
  grep -q Traceback $L/$TAG.log && RC=99
  echo "$(date '+%m-%d %H:%M') END($RC) gpu$G: $CMD" >> $L/worker.log
done
