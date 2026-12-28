#!/usr/bin/env bash
# Live status of the review experiment queue. Run: bash scripts/kbs/watch_review.sh   (Ctrl+C to quit)
cd "$(dirname "$0")/../.."
STEPS="seeds adam t5clean judge e2e img asr"
while true; do
  clear; echo "KrishokAI review queue  —  $(date '+%H:%M:%S')"; echo
  done_n=0
  for s in $STEPS; do
    # only the latest marker counts (log also holds aborted earlier attempts, before 18:05)
    m=$(grep -E "(START|END  ) $s( |$)" logs/kbs/review_queue.log 2>/dev/null | awk '($1" "$2)>="[2026-12-24 18:05"' | tail -1)
    case "$m" in
      *"END   $s (exit 0)"*) st="DONE"; done_n=$((done_n+1));;
      *"END   $s"*) st="FAILED";;
      *"START $s"*) st="RUNNING";;
      *) st="waiting";;
    esac
    last=$(tail -c 300 "logs/kbs/review_$s.log" 2>/dev/null | tr '\r' '\n' | grep -v '^\s*$' | tail -1 | cut -c1-90)
    printf "%-8s %-8s %s\n" "$s" "$st" "$([ "$st" = RUNNING ] && echo "$last")"
  done
  echo; echo "Overall: $done_n/7 steps done ($((done_n*100/7))%)"
  echo "Seed runs finished: $(ls outputs/kbs/review/review_seeds_*.json 2>/dev/null | wc -l)/10"
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/GPU: /'
  sleep 20
done
