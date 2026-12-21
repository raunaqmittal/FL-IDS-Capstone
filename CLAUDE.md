# FL-IDS: AI Assistant Context

## What is this project?
A final-year capstone and research paper: a **Federated Learning Intrusion Detection System** for IoT networks that stays accurate when some clients are malicious.

- 50 simulated IoT gateways each train a small MLP on their own network traffic (non-IID, Dirichlet alpha 0.5). 20 are sampled per round.
- Clients send only model weights. The server never sees raw data.
- Some clients are poisoned (Byzantine). The server scores every update and down-weights suspicious ones.
- **Datasets** (chosen with `data.dataset` in `config.yaml`, or `FL_DATASET=<name>` for one run):

  | Name | Role | Train / val / test rows | Features | Classes |
  |---|---|---|---|---|
  | `nf_ton_iot_v2` | Main (default) | 657,881 / 91,237 / 182,228 | 34 | 10 |
  | `ciciot2023` | Second: real IoT devices | 866,524 / 123,712 / 247,410 | 37 | 8 families |

- Raw data: `ciciot2023` downloads from Kaggle automatically; `nf_ton_iot_v2` is downloaded by hand from the University of Queensland into `artifacts/raw/TON IoT/data/` (link in `data_loader.py`).
- Data is leak-free (`build_dataset()` in `data_pipeline.py`): duplicates removed, split 70/10/20, then median, feature filters and scaler fitted on training rows only, scaled values clipped to +-10. No row appears in two splits. Big classes are capped at 200,000 unique rows.
- FL starts from seeded random weights. The centralized baseline is a reference only: selected on `val_set.npz`, tested once.
- Main metric: **macro F1**, because classes are very imbalanced. Accuracy alone is misleading.

### Research gaps and our answers
| Gap | Answer |
|---|---|
| Honest non-IID clients look malicious | Score only the **final layer**, using cosine similarity + MAD |
| One client can dominate the average | **Capped simplex** limits each client's weight |
| Hard accept/reject bans noisy clients | **EMA reputation** + temperature softmax |

### Strategies
| Key | What it is | File in `src/components/server/` |
|---|---|---|
| `robust` | AL-CMT (Variant A): clip, cosine, MAD, EMA, softmax, capped simplex | `aggregator.py` |
| `triage` | **MSFT, the main novelty**: AL-CMT + an SVD penalty for suspicious clients only (`triage_scores()`) | `triage_aggregator.py` |
| `ssfg` | Variant C: SVD filter on all clients | `ssfg_aggregator.py` |
| `perclass` | AL-CMT with cosine + MAD scored per class row of the final layer; each client judged by its worst row | `perclass_aggregator.py` |
| `perclass_ae` | Same, with an autoencoder scoring each class row instead of cosine | `perclass_aggregator.py` |
| `ae` | Variant B: AL-CMT with cosine replaced by autoencoder reconstruction error | `ae_scorer.py` |
| `hra` | HRA 2026 competitor | `hra_aggregator.py` |
| `fedavg`, `fedavg_uniform`, `trimmed_mean`, `krum`, `geomed`, `layerwise_cosine_krum` | Baselines | `baselines.py` |
| `full_model_cosine`, `final_no_simplex` | Ablations of AL-CMT | `ablation_aggregators.py` |

`fedavg` weights clients by data size; our defences weight them equally, so compare defences against `fedavg_uniform`.

## Working rules

1. **Scope:** do only what was asked. Report other problems you notice; leave them unfixed.
2. **Simple code:** the author is a 4th-year student who must explain every line. Write short, readable code and the smallest change that works.
3. **Reuse first:** the scoring helpers live in `aggregator.py`; import them. A new file or dependency needs a one-line reason.
4. **Honest results:** every number in a doc or reply must come from a result file you opened; name the file. Call something "better" only when a run shows it, and mention missing seeds or short runs.
5. **Comparable results:** compare runs only when dataset, starting weights, attack start round, evaluation data and round count all match.
6. **Protect data:** before running a script or test, check what it writes. Get the user's approval before deleting or overwriting anything in `artifacts/`.
7. **Long runs:** a 50-round experiment takes about 5 to 6 minutes on GPU, a full suite takes hours. Ask before starting one; use 2 rounds for a smoke test.
8. **Docs:** update a doc only when your change makes it wrong or the user asks.
9. **Reports:** short and plain. Say what changed, how it was checked, and what is still unverified.

## Design rules

- **Settings** live in `src/configs/config.yaml`, read through `CONFIG`. **Paths** come from `src/configs/paths.py`.
- **All defense logic runs on the server** and uses only client weights: no server-side data for scoring, no defense code on clients.
- **Clients run only the MLP.** CNNs, transformers, LLMs, blockchain and homomorphic encryption are out of scope (too heavy for IoT).
- **Attacks** are functions in `attacker.py`. Single-client attacks (label flip, sign flip, backdoor) are called from `FLIDSClient.fit()`. Colluding attacks (Min-Max, Min-Sum, LIE, trust-then-strike) are applied in `apply_colluding_attack()` in `training_pipeline.py`, because they need several attackers' updates.
- **EMA reputation** goes through `update_ema()` in `aggregator.py` for every defence.
- **A new strategy** is a Flower `Strategy` class registered in `_build_strategy()` in `training_pipeline.py`.
- Use `from src.logging.logger import logging`, and wrap errors in `FLIDSException`.

## File structure
```
src/
  configs/        config.yaml (all settings), config.py (dataset choice + meta.json), paths.py
  components/
    data/         data_loader.py (one raw parquet per dataset), feature filters, partitioner
    model/        MLPClassifier [256, 128, 64], LayerNorm by default (BatchNorm optional)
    client/       client.py (training + single-client attacks), attacker.py (attack maths)
    server/       all aggregation strategies, server.py (initial weights, test-set evaluation)
    evaluation/   metrics and result CSV writers
  pipelines/      data, centralized_training, training (FL loop), attack, evaluation
tests/            see "Tests"
notebooks/        older EDA and result plots (IDS2017/2018 era)
run_all_experiments.py     experiment suites for the training pipeline
run_refined_queue.py, run_gpu_queue.ps1, prepare_non_iid_partitions.py   Aarush's Ray campaign
prepare_paper_results.py, balanced_accuracy_table.py, newres.py           his plot/table scripts (old paths)
run_*_queue.ps1            older batches; their arguments no longer match the Ray runner
scripts/reset_artifacts.py   DELETES shards, preprocessed files and models (old flat layout)
artifacts/
  raw/                     raw downloads and one <dataset>_raw.parquet each (git-ignored)
  <dataset>/data           client_0000.npz ... client_0049.npz
  <dataset>/preprocessed   scaler, label encoder, feature list, meta.json, val_set.npz, test_set.npz
  <dataset>/models, results, plots
  ids2018_old_results/     old IDS2017/IDS2018 runs (Aarush's 80 runs, paper_analysis, early_runs): record only, never compare
```
`meta.json` holds the dataset's feature count, class list and label-flip classes; `config.py` copies them into `CONFIG`, so the values in `config.yaml` are only placeholders.

## Two ways to run experiments
| | Training pipeline | Ray simulation |
|---|---|---|
| Entry | `run_all_experiments.py`, `src/pipelines/training_pipeline.py` | `tests/test_50_client_simulation.py` (a CLI script, not a test) |
| Strategies | All | `fedavg`, `robust` |
| Starts from | Seeded random weights | Random weights |
| Attack starts | Round 11 | Round 1 |
| Malicious clients | Random, seeded | Lowest client IDs |
| Scored on | Server test set | Clients' validation data |
| Needs Ray | No | Yes (not installed in `venv`) |
| Verified after the merge | Yes | No |

## Aarush's work
Merged through pull request #5 (2026-12-21). `client.py` is his version (multi-class label flip with `source_classes` and `label_flip_rate`, confusion-matrix `evaluate()`) plus our fixes. `aggregator.py` has his constructor overrides and `client_detection.csv` telemetry. His Ray runner is `tests/test_50_client_simulation.py`.

The main runner (`training_pipeline.py`) has its own versions of these: a `seed` argument, `metrics<suffix>.csv` (per-class table), `client_detection<suffix>.csv` (every one of our defences) and an `asr` column for backdoor runs. Not used: his run folders.

## Docs folder
When a doc and the code disagree, trust the code and `config.yaml`.

```
docs/
  context.md, ProjectOverview.md, approach_pipeline_analysis.md   living docs: keep these up to date
  research/     paper analyses and Gemini reports (reference, rarely edited)
  archive/      old plans and results from the IDS2017/IDS2018 period (do not update)
```

| File | Read it for | Status |
|---|---|---|
| `context.md` | Detailed module-by-module reference | Current (rewritten 2026-12-21) |
| `ProjectOverview.md` | What we build, the 3 problems, what is and is not novel | Current (rewritten 2026-12-21) |
| `approach_pipeline_analysis.md` | Each defence step, known weaknesses, planned changes, experiment plan | Current (rewritten 2026-12-21) |
| `research/Byzantine-Robust FL for IoT IDS (latest research).md` | Gemini report (Dec 2026): dataset choice, comparable papers, pipeline upgrades | Current, but several cited preprints are unverified ("RepGuard" could not be found) |
| `research/deep_paper_analysis.md` | Comparison with 10 related papers | Says norm clipping is missing (it was added); credits LIE to the wrong paper |
| `research/dataset_and_pipeline_research_prompt.md` | The prompt that produced the Gemini report | Reference |
| `research/gemini/` | Earlier long literature reviews | Background |
| `archive/` | `experiment_results_analysis`, `baseline_model_analysis`, `final_experiment_plan`, `novelty_implementation_plan`, earlier paper notes | **Old IDS2017/IDS2018 setup** |

`README.md` was rewritten on 2026-12-21 and makes no result claims. When the method or datasets change, update the three living docs and `README.md` together.

## Known issues (checked 2026-12-21)
Remove an entry once it is fixed.

1. **No attack results yet.** The new datasets have only clean, single-seed runs (`run_baselines.py`): centralized test macro F1 0.722 (`nf_ton_iot_v2`) and 0.686 (`ciciot2023`), from `baseline_metrics.csv`. Everything in `artifacts/ids2018_old_results/` is from the old leaky IDS2018/IDS2017 setups.
2. **Clean FL is below the centralized baseline,** and on `nf_ton_iot_v2` our defences score about 0.02 macro F1 below `fedavg_uniform` with no attackers (`round_results_clean_*.csv`, one seed).
3. **Rare classes in `nf_ton_iot_v2`:** backdoor has 82 training rows (2 clients) and ransomware 391 (14 clients). 94% of its raw rows were duplicates.
4. **AL-CMT rarely detects label flipping** (about 2% flagged in the old runs). Likely cause: a flip changes only two rows of the final layer, and flattening the layer hides it. Planned fix: score each class row separately (LFighter).
5. **MSFT stage 2 only looks at clients that already failed stage 1,** so it cannot catch label flippers. Planned to be replaced by per-class row scoring.
6. **Some features are nearly constant** after clipping (7 across the two main datasets); a log transform on byte/packet counters is untested.
7. **`evaluation_pipeline.py` looks for file names that current runs do not produce.**
8. **`scripts/reset_artifacts.py`, the four `run_*_queue.ps1`, the three paper scripts and the notebooks use old paths or arguments.**

## Tests
`python -m pytest` is safe and green (132 tests). Tests use synthetic data and `tmp_path`; only `test_labels.py` reads a real shard (read-only). Shared fixtures are in `tests/conftest.py`, which also excludes `test_50_client_simulation.py` (a CLI runner).

Every run of any `src` code creates a log file in `src/logs/`; delete the ones you create.

## Common commands (from the repo root, Windows)
```powershell
venv\Scripts\activate

# Tests
python -m pytest -q

# One experiment, then a suite (long). Suites: clean, label_flip, backdoor, min_max, lie, mimicry, ablation, all
python -c "from src.pipelines.training_pipeline import run_experiment; run_experiment(results_suffix='_my_run', strategy_name='triage')"
python run_all_experiments.py --exp clean
# Clean baselines for every strategy, then the attack sanity check (fedavg_uniform, 30% attackers), both datasets
python run_baselines.py
python run_attack_sanity.py

# Rebuild the current dataset (1-2 min once its raw parquet exists; overwrites its shards and preprocessed files)
python -m src.pipelines.data_pipeline
# Baseline for the current dataset (overwrites artifacts/<dataset>/models/baseline_mlp.pth)
python -m src.pipelines.centralized_training_pipeline
# Same commands for the second dataset
$env:FL_DATASET = "ciciot2023"; python -m src.pipelines.data_pipeline; Remove-Item Env:FL_DATASET
```
Result CSVs are **appended to**, so use a new `results_suffix` for each run. `run_all_experiments.py` uses fixed names; move old CSVs away before repeating a suite.
