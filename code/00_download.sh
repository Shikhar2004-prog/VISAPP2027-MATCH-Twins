#!/bin/bash
# extra data + models (run in tmux pos:dl2)
cd /storage/shikhar/visapp_pos/data/raw
wget -c -q http://images.cocodataset.org/annotations/annotations_trainval2014.zip && unzip -n -q annotations_trainval2014.zip
python - <<'PY'
from datasets import load_dataset
ds = load_dataset("lmms-lab/POPE", "default")
print(ds)
ds.save_to_disk("/storage/shikhar/visapp_pos/data/raw/pope")
PY
for m in Qwen/Qwen3-VL-4B-Instruct Qwen/Qwen3-VL-8B-Instruct OpenGVLab/InternVL3-2B-hf OpenGVLab/InternVL3-8B-hf llava-hf/llava-onevision-qwen2-7b-ov-hf HuggingFaceTB/SmolVLM2-2.2B-Instruct; do
  hf download $m --quiet || huggingface-cli download $m --quiet
  echo "got $m"
done
echo ALLDONE
