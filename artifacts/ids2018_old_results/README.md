# Old results: do not compare with new runs

These are Aarush's 80 FedAvg vs AL-CMT runs (2026-09-02) and the figures and tables built from them.

They used the old setup: CSE-CIC-IDS2018 with duplicate rows shared between train and test, and code
from before the December 2026 fixes (norm clipping, class weights, attacks, LayerNorm default).
Keep them as a record only. New results live in `artifacts/<dataset>/results/`.

`run.log` files and `results.zip` were left out of git to save space (about 80 MB).
`prepare_paper_results.py`, `balanced_accuracy_table.py` and `newres.py` in the repo root still
point at the old `artifacts/results/2026-09-02` and `paper_analysis/` paths.

`early_runs/` holds the round and trust-score CSVs from June and July 2026 (training pipeline).
The `*_ratio_*` and `weighted_v2` files used CIC-IDS2017; the rest used the leaky IDS2018 data.
The `*_lie_30pct` files are effectively clean runs, because the LIE attack had no effect then.
