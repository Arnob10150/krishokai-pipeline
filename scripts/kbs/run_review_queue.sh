#!/usr/bin/env bash
# Sequential GPU queue for the review-revision experiments; logs to logs/kbs/review_<step>.log
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
for step in "$@"; do
  case $step in
    t5clean) cmd="scripts/kbs/exp16_t5_clean.py" ;;
    judge)   cmd="scripts/kbs/exp19_fidelity_judge.py" ;;
    e2e)     cmd="scripts/kbs/exp18_e2e.py" ;;
    seeds)   cmd="scripts/kbs/exp15_review_seeds.py seeds" ;;
    adam)    cmd="scripts/kbs/exp15_review_seeds.py adam" ;;
    img)     cmd="scripts/kbs/exp17_image_dedup.py train" ;;
    asr)     cmd="scripts/kbs/exp20_asr.py" ;;
    *) echo "unknown $step"; continue ;;
  esac
  echo "[$(date '+%F %T')] START $step" >> logs/kbs/review_queue.log
  $PY $cmd > "logs/kbs/review_$step.log" 2>&1; rc=$?
  echo "[$(date '+%F %T')] END   $step (exit $rc)" >> logs/kbs/review_queue.log
done
echo "[$(date '+%F %T')] QUEUE DONE $*" >> logs/kbs/review_queue.log
