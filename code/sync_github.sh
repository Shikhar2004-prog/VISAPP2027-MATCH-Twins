#!/bin/bash
# Mirror /storage/shikhar/visapp_pos to the private repo Shikhar2004-prog/VISAPP2027-MATCH-Twins.
# Regenerates STATUS.md (job queue + latest headline numbers), refreshes analysis, commits and pushes.
# usage: code/sync_github.sh "commit message"
set -e
cd /storage/shikhar/visapp_pos
MSG=${1:-"Sync research folder"}
(cd code && python 06_analyze.py > /dev/null 2>&1 || true; python 11_twin_robust.py > /dev/null 2>&1 || true; python 07_selective.py > /dev/null 2>&1 || true; python 14_ground_audit.py > /dev/null 2>&1 || true; python 15_numbers.py > /dev/null 2>&1 || true; python 08_figs.py > /dev/null 2>&1 || true)
bash paper/build.sh > logs/build.log 2>&1 || true
python code/status.py > STATUS.md
git add -A
git commit -q -m "$MSG

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || echo "nothing to commit"
git push -q origin HEAD:master
echo "pushed $(git rev-parse --short HEAD)"
