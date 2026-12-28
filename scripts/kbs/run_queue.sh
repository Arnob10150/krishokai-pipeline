#!/usr/bin/env bash
# Sequential GPU queue for the KBS-manuscript experiments. Each step logs to
# logs/kbs/<step>.log; a failing step is recorded but does not stop the queue.
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python
run() {
  name=$1; shift
  echo "[$(date +%H:%M:%S)] START $name" | tee -a logs/kbs/queue.log
  "$PY" "$@" > "logs/kbs/$name.log" 2>&1
  echo "[$(date +%H:%M:%S)] END   $name (exit $?)" | tee -a logs/kbs/queue.log
}
for step in "$@"; do
  case $step in
    backbones)  run backbones  scripts/kbs/exp3_dialect_comparisons.py backbones ;;
    optimizers) run optimizers scripts/kbs/exp3_dialect_comparisons.py optimizers ;;
    ablation)   run ablation   scripts/kbs/exp3_dialect_comparisons.py ablation ;;
    optuna)     run optuna     scripts/kbs/exp1_optuna_banglabert.py ;;
    pso)        run pso        scripts/kbs/exp2_pso_banglabert.py ;;
    imgtrain)   run imgtrain   scripts/kbs/exp7_image_models.py train ;;
    imgeval)    run imgeval    scripts/kbs/exp7_image_models.py eval ;;
    gradcam)    run gradcam    scripts/kbs/exp9_gradcam.py ;;
    t5)         run t5         scripts/kbs/exp6_t5_50ep_earlystop.py ;;
    rag)        run rag        scripts/kbs/exp8_rag_k_sweep.py ;;
    stats)      run stats      scripts/kbs/exp10_stats.py ;;
    *) echo "unknown step $step" ;;
  esac
done
echo "[$(date +%H:%M:%S)] QUEUE DONE" | tee -a logs/kbs/queue.log
