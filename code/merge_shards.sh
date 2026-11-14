#!/bin/bash
# wait for all 6 Mask-Aug test-dev shards, merge them, rebuild tables + paper, push
cd /storage/shikhar/visapp_pos
D=results/probe/qwen25vl3b+maskaug
until [ "$(cat $D/gqa_testdev.plain.jsonl.shard* 2>/dev/null | grep -c .)" -ge 12578 ] && ! pgrep -f "maskaug --bs 16 --shard" >/dev/null; do sleep 60; done
cat $D/gqa_testdev.plain.jsonl.shard* > $D/gqa_testdev.plain.jsonl
python - <<'PY'
import json
L=[json.loads(l) for l in open("/storage/shikhar/visapp_pos/results/probe/qwen25vl3b+maskaug/gqa_testdev.plain.jsonl")]
print("merged", len(L), "unique", len({r["qid"] for r in L}))
PY
rm $D/gqa_testdev.plain.jsonl.shard*
(cd code && python 06_analyze.py >/dev/null 2>&1; python 09_tables.py >/dev/null; python 15_numbers.py >/dev/null 2>&1)
bash paper/build.sh && cp paper/main.pdf paper/VISAPP2027_MatchedTwins_final.pdf && bash paper/make_overleaf.sh
bash code/sync_github.sh "All experiments complete: Mask-Aug GQA test-dev merged from 6 GPU shards; final tables and PDF"
echo MERGED_DONE
