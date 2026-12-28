#!/bin/bash
# Fix-round queue: waits for the already-running exp18c, then runs the MuRIL check and Bengali ASR one at a time.
cd "/f/Thesis code/MAIN/Thesis V2"; PY=.venv/Scripts/python; Q=logs/kbs/review_queue.log; export PYTHONIOENCODING=utf-8
until grep -q '"fix2|dialect_normalised"\|Traceback\|fatal exception' logs/kbs/review_exp18c.log; do sleep 20; done
grep -q '"fix2|dialect_normalised"' logs/kbs/review_exp18c.log; echo "[$(date '+%F %T')] END   exp18c (exit $?)" >> $Q
sleep 5
for step in muril asrbn; do
  echo "[$(date '+%F %T')] START $step" >> $Q
  if [ $step = muril ]; then (cd scripts/kbs && ../../$PY exp21_muril_serving_check.py) > logs/kbs/review_$step.log 2>&1; rc=$?
  else ASR_MODEL=bangla-speech-processing/BanglaASR $PY scripts/kbs/exp20_asr.py > logs/kbs/review_$step.log 2>&1; rc=$?; fi
  echo "[$(date '+%F %T')] END   $step (exit $rc)" >> $Q
done
