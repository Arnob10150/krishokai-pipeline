# KrishokAI — Knowledge-Based Systems manuscript experiments

Everything that the KBS manuscript (`release/kbs_manuscript/main.tex`) reports
beyond the thesis is produced by the scripts in this folder. All of them read
the same splits as the thesis (`scripts/training/pooled_8class_data.py`,
`scripts/ocr_multicrop/train_classifier.py`, `scripts/evaluation/evaluate_rag_from_dataset.py`)
and write raw results to `outputs/kbs/`.

| Step | Script | What it produces |
|---|---|---|
| shared | `common_dialect.py` | data split, switchable BanglaBERT-Agri head (for ablations), optimizer factory incl. Lion, early stopping, extended metric suite (κ, MCC, F2, CSI, FMI, ECE, AUC …) |
| 1 | `exp1_optuna_banglabert.py` | Optuna/TPE search (20 trials, 35 % proxy slice, median pruner) + full retrain of the winner |
| 2 | `exp2_pso_banglabert.py` | Particle-swarm search with the identical budget/space + full retrain |
| 3–5 | `exp3_dialect_comparisons.py optimizers|backbones|ablation [names…]` | optimizer-to-optimizer, base-model-to-base-model and head-ablation studies (6-epoch protocol, TEST once each) |
| 6 | `exp6_t5_50ep_earlystop.py` | BanglaT5 with a 50-epoch budget and early stopping; BLEU/chrF/chrF++/TER/exact/fidelity |
| 7 | `exp7_image_models.py train|eval` | EfficientNet-B0 and MobileNetV3-Large with the ResNet-50 recipe; extended metrics + saved test probabilities |
| 8 | `exp8_rag_k_sweep.py` | retrieval quality for k ∈ {1,2,3,5,7,10,15} × 4 strategies, per-query rows |
| 9 | `exp9_gradcam.py` | Grad-CAM / Grad-CAM++ local panels and class-level (global) maps for two models |
| 10 | `exp10_stats.py` | bootstrap CIs, McNemar, paired bootstrap, Friedman + Nemenyi, Wilcoxon; re-scores the deployed ensemble on TEST |
| — | `make_figures.py` | every manuscript figure at 600 dpi (`release/kbs_manuscript/figures/`) |
| — | `make_tables.py` | every manuscript table + `macros.tex` (numbers are never typed by hand) |
| — | `run_queue.sh step…` | sequential GPU queue, logs to `logs/kbs/` |

Reproduce everything:

```bash
bash scripts/kbs/run_queue.sh optimizers ablation optuna pso t5 imgtrain imgeval gradcam backbones rag stats
python scripts/kbs/make_figures.py && python scripts/kbs/make_tables.py
cd release/kbs_manuscript && xelatex main && bibtex main && xelatex main && xelatex main
```

Protocol reminders: every selection decision is made on the validation split;
each test split is evaluated exactly once per final model; seeds are fixed (42);
the deployed dialect classifier is never used to re-rank BanglaT5 outputs (it is
a fidelity judge only).
