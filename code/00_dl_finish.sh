#!/bin/bash
cd /storage/shikhar/visapp_pos/data/raw
python /storage/shikhar/visapp_pos/code/00_pdl.py > /storage/shikhar/visapp_pos/logs/pdl.log 2>&1
S=$(stat -c %s images.zip)
if [ "$S" = "21817965542" ]; then mkdir -p gqa_images && unzip -q -o images.zip -d gqa_images && echo UNZIPPED >> /storage/shikhar/visapp_pos/logs/pdl.log; else echo "SIZEFAIL $S" >> /storage/shikhar/visapp_pos/logs/pdl.log; fi
