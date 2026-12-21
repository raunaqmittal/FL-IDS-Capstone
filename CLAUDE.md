# FL-IDS: AI Assistant Context

## What is this project?
A final-year capstone and research paper: a **Federated Learning Intrusion Detection System** for IoT networks that stays accurate when some clients are malicious.

- 50 simulated IoT gateways each train a small MLP on their own network traffic (non-IID, Dirichlet alpha 0.5). 20 are sampled per round.
- Clients send only model weights. The server never sees raw data.
- Some clients are poisoned (Byzantine). The server scores every update and down-weights suspicious ones.
- Dataset: **CSE-CIC-IDS2018**, 40 features after preprocessing, 15 class labels (0 = Benign). It replaced CIC-IDS2017 on 2026-07-17.
- Data was rebuilt leak-free on 2026-12-21: 16.2M raw rows, 13.4M after removing duplicates, split 70/10/20 into train (9.39M, in the client shards) / `val_set.npz` (1.32M) / `test_set.npz` (2.64M). No row appears in two splits. Scaler and feature filters are fitted on train only (`build_dataset()` in `data_pipeline.py`).
- FL starts from seeded random weights. The centralized baseline is a reference only: it is selected on `val_set.npz` and tested once.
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
| `hra` | HRA 2026 competitor | `hra_aggregator.py` |
| `fedavg`, `fedavg_uniform`, `trimmed_mean`, `krum`, `geomed`, `layerwise_cosine_krum` | Baselines | `baselines.py` |
| `full_model_cosine`, `final_no_simplex` | Ablations of AL-CMT | `ablation_aggregators.py` |

`fedavg` weights clients by data size; our defences weight them equally, so compare defences against `fedavg_uniform`.

Variant B (`ae_scorer.py`, autoencoder scoring) exists but is not wired to any strategy key.

## Working rules

1. **Scope:** do only what was asked. Report other problems you notice; leave them unfixed.
2. **Simple code:** the author is a 4th-year student who must explain every line. Write short, readable code and the smallest change that works.
3. **Reuse first:** the scoring helpers live in `aggregator.py`; import them. A new file or dependency needs a one-line reason.
4. **Honest results:** every number in a doc or reply must come from a result file you opened; name the file. Call something "better" only when a run shows it, and mention missing seeds or short runs.
5. **Comparable results:** compare runs only when dataset, starting weights, attack start round, evaluation data and round count all match.
6. **Protect data:** before running a script or test, check what it writes. Get the user's approval before deleting or overwriting anything in `artifacts/`.
7. **Long runs:** a 30-round experiment takes roughly 35 minutes or more on GPU. Ask before starting one; use 2 rounds for a smoke test.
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
  configs/        config.yaml (all settings), config.py, paths.py
  components/
    data/         load, preprocess, partition into client shards
    model/        MLPClassifier [256, 128, 64], LayerNorm by default (BatchNorm optional) + weight get/set helpers
    client/       client.py (training + attack wiring), attacker.py (attack maths)
    server/       all aggregation strategies, server.py (initial weights, test-set evaluation)
    evaluation/   metrics and result CSV writers
  pipelines/      data, centralized_training, training (FL loop), attack, evaluation
tests/            see "Tests"
notebooks/        EDA, baseline and result plots (08 is the 2018 EDA)
run_all_experiments.py   experiment suites for the training pipeline
run_*_queue.ps1          older batches for the Ray runner
scripts/reset_artifacts.py   DELETES shards, preprocessed files and models
artifacts/
  raw/            source parquet files; the 2018 one is needed to rebuild everything
  preprocessed/   scaler, label encoder, feature list, val_set.npz, test_set.npz
  data/           client_0000.npz ... client_0049.npz
  models/  results/  plots/
experiment_logs/  logs of short 5-round Ray runs
app.py            comments only, does nothing
FL-IDS-Capstone-main-aarush/   teammate's copy (git-ignored), see below
```

## Two ways to run experiments
| | Training pipeline | Ray simulation |
|---|---|---|
| Entry | `run_all_experiments.py`, `src/pipelines/training_pipeline.py` | `tests/test_50_client_simulation.py` (a CLI script, not a test) |
| Strategies | All | `fedavg`, `robust` |
| Starts from | `baseline_mlp.pth` | Random weights |
| Attack starts | Round 11 | Round 1 |
| Malicious clients | Random, seeded | Lowest client IDs |
| Scored on | Server test set | Clients' validation data |
| Needs Ray | No | Yes (not installed in `venv`) |

## Teammate's folder (Aarush)
`FL-IDS-Capstone-main-aarush/` is a copy of this repo from 2026-07-25 plus his changes. Treat it as read-only; copy from it into the main repo.

- **Added:** a GPU Ray runner with many options, LayerNorm option, multi-class label flips, pooled confusion matrices, per-client detection logs, configurable partitioning, and paper table/plot scripts.
- **Missing from his `client.py`:** the Min-Max, Min-Sum, LIE and trust-then-strike attacks. Merge that file by hand to keep ours.
- **Results:** 80 runs in `artifacts/results/2026-09-02/`, FedAvg vs AL-CMT only. Each run has `summary.json`; tables are in `paper_analysis/tables/`.
- `prepare_paper_results.py` deletes and rebuilds all of `paper_analysis/`.

## Docs folder
When a doc and the code disagree, trust the code and `config.yaml`.

| File in `docs/` | Read it for | Status |
|---|---|---|
| `context.md` | Detailed module-by-module reference | Mostly current; its rounds/epochs/batch values are old |
| `approach_pipeline_analysis.md` | How each MSFT stage works, planned experiments | Current design; "expected results" are predictions |
| `deep_paper_analysis.md` | Comparison with 10 related papers | Current; says norm clipping is missing, but it was added |
| `deep_paper_analysis_1`, `paper_analysis_1`, `paper_analysis_2` | Earlier paper notes | Background |
| `novelty_implementation_plan.md` | Why MSFT is novel, ablation reasoning | Plan, already implemented (root copy is a shorter version) |
| `ProjectOverview.md` | Original blueprint and the 3 gaps | Names the old 2017 dataset |
| `experiment_results_analysis.md` | First attack results | **Old 2017 dataset** |
| `baseline_model_analysis.md` | Centralized baseline | **Old 2017 dataset** (57 features, 27 classes) |
| `final_experiment_plan.md` | June experiment plan | **Old 2017 dataset** |
| `gemini researches/` | Long literature reviews | Background |

`README.md` is a good overview, but its "beats SOTA" claims and expected ranking are not backed by results.

## Known issues (checked 2026-12-21)
Remove an entry once it is fixed.

1. **Classes 9 (DoS-SlowHTTPTest) and 11 (FTP-BruteForce) are almost empty** (2 training rows each, 1 and 0 test rows). Their flows have identical features but different labels, so de-duplication removed them. Decide how to handle them before running experiments.
2. **`baseline_mlp.pth` is stale:** trained on the old leaky data with 44 features and BatchNorm. Retrain with `centralized_training_pipeline` (long run) before quoting a baseline.
3. **No trustworthy results yet.** Every CSV and model in `artifacts/` (and Aarush's 80 runs) predates the Dec 2026 fixes and the leak-free data, so none is comparable with new runs. `*_lie_30pct` files are effectively clean runs. MSFT has no full run.
4. **AL-CMT rarely detects label flipping:** about 2% of malicious updates flagged at 30% attackers in Aarush's runs. The HOIC-to-Benign flip barely hurts FedAvg either.
5. **`artifacts/results/*_ratio_*.csv` and `weighted_v2` use the old 2017 dataset.**
6. **`evaluation_pipeline.py` looks for file names that current runs do not produce.**

## Tests
`python -m pytest` is safe and green (97 tests). Tests use synthetic data and `tmp_path`; only `test_labels.py` reads a real shard (read-only). Shared fixtures are in `tests/conftest.py`, which also excludes `test_50_client_simulation.py` (a CLI runner).

Every run of any `src` code creates a log file in `src/logs/`; delete the ones you create.

## Common commands (from the repo root, Windows)
```powershell
venv\Scripts\activate

# Tests
python -m pytest -q

# One experiment, then a suite (long). Suites: clean, label_flip, backdoor, min_max, lie, mimicry, ablation, all
python -c "from src.pipelines.training_pipeline import run_experiment; run_experiment(results_suffix='_my_run', strategy_name='triage')"
python run_all_experiments.py --exp clean

# Rebuild data (about 4 min, overwrites all shards and preprocessed files) and baseline (long, overwrites baseline_mlp.pth)
python -m src.pipelines.data_pipeline
python -m src.pipelines.centralized_training_pipeline
```
Result CSVs are **appended to**, so use a new `results_suffix` for each run. `run_all_experiments.py` uses fixed names; move old CSVs away before repeating a suite.
