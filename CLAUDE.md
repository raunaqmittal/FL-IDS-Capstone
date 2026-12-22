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
| Honest non-IID clients look malicious | Score only the **final layer** of each client's **update** (weights minus the global model), using cosine similarity + MAD |
| One client can dominate the average | **Capped simplex** limits each client's weight |
| Hard accept/reject bans noisy clients | **EMA reputation** + temperature softmax |

### Strategies
| Key | What it is | File in `src/components/server/` |
|---|---|---|
| `robust` | AL-CMT (Variant A): clip, cosine, MAD, EMA, softmax, capped simplex | `aggregator.py` |
| `triage` | MSFT: AL-CMT + an SVD penalty for suspicious clients only (`triage_scores()`) | `triage_aggregator.py` |
| `ssfg` | Variant C: SVD filter on all clients | `ssfg_aggregator.py` |
| `perclass` | **Candidate main contribution** (not decided, see known issue 3): AL-CMT with cosine + MAD scored per class row of the final layer; each client judged by its worst row | `perclass_aggregator.py` |
| `perclass_ae` | Same, with an autoencoder scoring each class row instead of cosine | `perclass_aggregator.py` |
| `flippair` | **Best against label flip so far** (see known issue 3): AL-CMT with the flip-pair score (`flip_pair_scores()`: a tight group against the majority on one class row, plus another row pulled toward that class) and a cap that keeps weight ratios (`cap_keeping_ratios()`) | `perclass_aggregator.py` |
| `ae` | Variant B: AL-CMT with cosine replaced by autoencoder reconstruction error | `ae_scorer.py` |
| `hra` | HRA 2026 competitor | `hra_aggregator.py` |
| `fedavg`, `fedavg_uniform`, `trimmed_mean`, `krum`, `geomed`, `layerwise_cosine_krum` | Baselines | `baselines.py` |
| `full_model_cosine`, `final_no_simplex` | Ablations of AL-CMT | `ablation_aggregators.py` |

`fedavg` weights clients by data size; our defences weight them equally, so compare defences against `fedavg_uniform`.

All nine of our defences subclass `TrustAggregator` in `aggregator.py`, which runs the shared steps: take each client's update (weights minus the global model), clip it to the median update norm, score, flag, EMA, weights, then new global model = old global model + weighted average of the clipped updates. A defence only overrides `score_clients()` (`flippair` and `final_no_simplex` also override `trust_weights()`).

## Working rules

1. **Scope:** do only what was asked. Report other problems you notice; leave them unfixed.
2. **Simple code:** the author is a 4th-year student who must explain every line. Write short, readable code and the smallest change that works.
3. **Reuse first:** the scoring helpers live in `aggregator.py`; import them. A new file or dependency needs a one-line reason.
4. **Honest results:** every number in a doc or reply must come from a result file you opened; name the file. Call something "better" only when a run shows it, and mention missing seeds or short runs.
5. **Comparable results:** compare runs only when dataset, starting weights, attack start round, evaluation data and round count all match.
6. **Protect data:** before running a script or test, check what it writes. Get the user's approval before deleting or overwriting anything in `artifacts/`.
7. **Long runs:** a 50-round experiment is estimated at 5 to 6 minutes on GPU (not yet timed), a full suite takes hours. `--workers` shortens a queue: in a trial of six 6-round runs on `nf_ton_iot_v2`, 3 workers were 2.5 times faster and 6 workers 3.1 times faster than one by one, with identical results. Ask before starting one; use 2 rounds for a smoke test.
8. **Docs:** update a doc only when your change makes it wrong or the user asks.
9. **Reports:** short and plain. Say what changed, how it was checked, and what is still unverified.

## Design rules

- **Settings** live in `src/configs/config.yaml`, read through `CONFIG`. **Paths** come from `src/configs/paths.py`.
- **All defense logic runs on the server** and uses only client weights: no server-side data for scoring, no defense code on clients.
- **Clients run only the MLP.** CNNs, transformers, LLMs, blockchain and homomorphic encryption are out of scope (too heavy for IoT).
- **Attacks:** label flip and sign flip are inside `FLIDSClient.fit()`; the backdoor trigger and the colluding-attack maths are functions in `attacker.py`. Colluding attacks (Min-Max, Min-Sum, LIE) are applied in `apply_colluding_attack()` in `training_pipeline.py`, because they need several attackers' updates.
- **EMA reputation** goes through `update_ema()` in `aggregator.py` for every one of our defences (HRA has its own).
- **A new defence** is a `TrustAggregator` subclass with a `score_clients()` method, registered in `_build_strategy()` in `training_pipeline.py` and listed in `run_experiments.py`.
- **Refactors** of the aggregation code must be checked with a fixed-seed run before and after: the result CSVs must be identical.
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
  pipelines/      data, centralized_training, training (FL loop), evaluation (summary table + plots)
  logs/           one log file per run (git-ignored)
tests/            see "Tests"
notebooks/        01 dataset overview, 02 client split, 03 results (current datasets)
analysis/         label_flip_offline: scripts and output of the offline score tests behind `flippair` (evidence, not pipeline)
run_experiments.py         THE experiment runner: suites baseline, clean, sanity, main, ablation, sensitivity
run_refined_queue.py, run_gpu_queue.ps1, prepare_non_iid_partitions.py   Aarush's Ray campaign (needs Ray)
prepare_paper_results.py, balanced_accuracy_table.py, newres.py           plot/table scripts for the Ray campaign's run folders
run_*_queue.ps1            older Ray batches
experiment_logs/           console logs of the old IDS2018 Ray runs (record only)
artifacts/
  raw/                     raw downloads and one <dataset>_raw.parquet each (git-ignored)
  <dataset>/data           client_0000.npz ... client_0049.npz
  <dataset>/preprocessed   scaler, label encoder, feature list, meta.json, val_set.npz, test_set.npz
  <dataset>/models, results, plots
  <dataset>/results/old_30_rounds   first 30-round runs, before the change to 50 rounds: record only
  ids2018_old_results/     old IDS2017/IDS2018 runs (2026-09-02 = Aarush's 80 runs, paper_analysis, early_runs): record only, never compare
```
`meta.json` holds the dataset's feature count, class list and label-flip classes; `config.py` copies them into `CONFIG`, so the values in `config.yaml` are only placeholders.

## Two ways to run experiments
| | Training pipeline | Ray simulation |
|---|---|---|
| Entry | `run_experiments.py`, `src/pipelines/training_pipeline.py` | `tests/test_50_client_simulation.py` (a CLI script, not a test) |
| Strategies | All | `fedavg`, `robust` |
| Starts from | Seeded random weights | Random weights |
| Attack starts | Round 11 | Round 1 |
| Malicious clients | Random, seeded | Lowest client IDs |
| Scored on | Server test set | Clients' validation data |
| Needs Ray | No | Yes (not installed in `venv`) |
| Verified | Yes | Only up to the point where Ray starts: it loads both datasets and builds its strategy, but has never completed a run on them |

## Aarush's work
Merged through pull request #5 (2026-12-21). `client.py` is his version (multi-class label flip with `source_classes` and `label_flip_rate`, confusion-matrix `evaluate()`) plus our fixes. `aggregator.py` has his constructor overrides and `client_detection.csv` telemetry. His Ray runner is `tests/test_50_client_simulation.py`.

The main runner (`training_pipeline.py`) has its own versions of these: a `seed` argument, `metrics<suffix>.csv` (per-class table), `client_detection<suffix>.csv` (every one of our defences, and HRA), and per-round columns for the recall of the attacked class (the label-flip source class), the aggregation time and, in backdoor runs, the success rate (`asr`). Also taken from his campaign: BatchNorm and gradient clipping as settings (`model.normalization`, `federated.gradient_clip_norm`), tried by the `training` sensitivity study. Not used: his run folders and per-family metrics.

The Ray scripts were pointed at the per-dataset folders on 2026-12-21: results go to `artifacts/<dataset>/results/<date>/`, label-flip families are the dataset's own classes, and the paper scripts read the newest dated folder. The paper scripts still contain IDS2018 family lists and are untested on the new datasets.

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

1. **Results so far: clean runs, the attack sanity check, and label flip for `robust`, `perclass` and `flippair`** (50 rounds, seed 42, `results/summary.csv` per dataset). No full defence-versus-attack table exists yet. Centralized test macro F1: 0.722 (`nf_ton_iot_v2`), 0.686 (`ciciot2023`). Older runs are records only: `results/old_weight_scoring/` (before defences scored updates), `results/old_30_rounds/`, and `artifacts/ids2018_old_results/` (old leaky setups).
2. **Clean runs: the cosine defences now cost almost nothing.** Clean macro F1 (last 5 rounds, `nf_ton_iot_v2` / `ciciot2023`): `fedavg_uniform` 0.607 / 0.660, `robust` 0.604 / 0.658, `perclass` 0.602 / 0.658; they flag 0.4-3.5% of honest clients. The two autoencoder defences are lower on `nf_ton_iot_v2` (0.584-0.587) and still flag larger clients more often. Before defences scored updates, they flagged 7-15% of honest clients, mostly the largest ones.
3. **Label flip: `flippair` recovers most of the attacked class, the older defences do not.** 30% attackers, 50 rounds, attacked-class recall in the last 5 rounds (`nf_ton_iot_v2` / `ciciot2023`, `results/summary.csv`): clean 0.93 / 0.80; undefended 0.65 / 0.55 (seed 42) and 0.72 / 0.39 (seed 43); `flippair` 0.89 / 0.74 (seed 42) and 0.92 / 0.73 (seed 43); `robust` 0.69 / 0.55 and `perclass` 0.74 / 0.65 (seed 42). `flippair` cuts the attackers' weight share from 0.31 to 0.17 / 0.14 but flags only 9-26% of them: it works through the weights, not the flags. Clean macro F1 0.600 / 0.656, with 2.6% / 3.4% of honest clients flagged. Two seeds, one flipped class, one attacker share: not yet a full result. The main contribution is still undecided.
4. **Attacks that hurt plain averaging** (`fedavg_uniform`, 30% attackers, seed 42). Label flip: attacked-class recall 0.93 to 0.65 and 0.80 to 0.55. Sign flip: macro F1 0.607 to 0.527 and 0.660 to 0.649. Min-Max (pushes against the average update): 0.607 to 0.564 and 0.660 to 0.651. Backdoor: success rate 0.96 and 0.99 with macro F1 unchanged. LIE has no clear effect on plain averaging and is kept only as a check against the defences. Min-Sum is no longer in the suites.
5. **MSFT stage 2 only looks at clients that already failed stage 1,** so it cannot catch label flippers.
6. **Rare classes in `nf_ton_iot_v2`:** backdoor has 65 client-training rows, held by 21 clients but only 2 with 10 rows or more; ransomware has 312, on 36 clients (13 with 10 or more). 94% of the raw rows were duplicates.
7. **Some features are nearly constant** after clipping; a log transform on byte/packet counters is untested.
8. **Each client's validation split (20% of its rows) is used only by the Ray runner.** Adding it to training was measured with a centralized model (8 epochs, 2 seeds, scored on `val_set.npz`): macro F1 changed by +0.018 and +0.003 on `nf_ton_iot_v2` and -0.003 and +0.001 on `ciciot2023`, which is within seed noise, so the split was kept.
9. **The backdoor's norm rescaling is nearly a no-op:** it rescales the whole poisoned model to the norm of the global model, and the two are almost equal. It is a plain data-poisoning backdoor, not a boosted one. Triggers are set per dataset in `config.yaml`.
10. **The Ray campaign scripts are untested on the new datasets** (Ray is not installed), and the three paper scripts still contain IDS2018 family lists.
11. **HRA keeps its original form:** it clips whole models, not updates, and averages weights directly. Clipping updates like our defences was tried and made it flag 92% and 99% of honest clients, so it was put back. In clean runs it still flags 26% / 39% of honest clients (its score is divided by the largest distance in the round, so someone is always penalised); clean macro F1 0.553 / 0.632.
12. **Local clutter, git-ignored:** a 2.5 GB torch installer in the repo root (kept on purpose, it may be needed for a reinstall) and a `venv` that still points at the old folder `Videos\FL IDS` (it works only when commands are run from the repo root).
13. **One run did not repeat exactly** (2026-12-22): a 50-round `hra` clean run gave slightly different client losses from round 1 (macro F1 0.547 against 0.553 on `nf_ton_iot_v2`); a second try and four 2-round tries matched the earlier run exactly. Cause unknown. If a fixed-seed check fails, repeat it once before blaming the code.
14. **The capped simplex hands weight back to distrusted clients.** `project_capped_simplex()` shares what it cuts off the top weights equally among all clients. Example: 14 honest clients and 6 with reputation -2 get 0.6% of the weight after the softmax and 13.5% after the projection. `flippair` uses `cap_keeping_ratios()` instead (attacked-class recall 0.88 to 0.89 and 0.70 to 0.74). A trial with no cap at all gave 0.92 / 0.79 (scratch runs, not kept). The other defences still use the projection; changing them means rerunning their results.
15. **`flippair` does not defend sign flip** (seed 42, 30%): macro F1 0.533 / 0.649 against 0.527 / 0.649 undefended. Under Min-Max it gives 0.575 / 0.653 against 0.564 / 0.651. Its score looks only for label flips; `robust` has not been run under these attacks yet.
16. **The Gemini report's top suggestion did not work on real updates** (`docs/archive/false-positive-research.md`, Rank 1 triple-product score): AUC about 0.5 even with the true class pair given. One part of it is kept in `flippair` (a row moving toward another class's global row). Replacing MAD by the Qn scale changed flag rates by under 1 point. Tested offline on recorded updates of seed 42.

## Tests
`python -m pytest` is safe and green (174 tests). Tests use synthetic data and `tmp_path`; only `test_labels.py` reads a real shard (read-only). Shared fixtures are in `tests/conftest.py`, which also excludes `test_50_client_simulation.py` (a CLI runner).

Every run of any `src` code creates a log file in `src/logs/`; delete the ones you create.

## Common commands (from the repo root, Windows)
```powershell
venv\Scripts\activate

# Tests
python -m pytest -q

# Experiments on both datasets (long). Finished runs are skipped. Suites: baseline, clean, sanity, main, ablation, sensitivity
python run_experiments.py --suite sanity --workers 3      # --workers N runs N experiments at once; results are identical
python run_experiments.py --suite main --seeds 42 43 44 --attacks label_flip lie
python run_experiments.py --suite sensitivity --studies alpha defence     # studies: alpha, defence, flip_rate, flip_class, sign_scale, training
# Summary table (accuracy, precision, recall, F1, detection rates) and plots for the current dataset
python -m src.pipelines.evaluation_pipeline
# One experiment by hand
python -c "from src.pipelines.training_pipeline import run_experiment; run_experiment(results_suffix='_my_run', strategy_name='perclass', seed=42)"

# Rebuild the current dataset (1-2 min once its raw parquet exists; overwrites its shards and preprocessed files)
python -m src.pipelines.data_pipeline
# Baseline for the current dataset (overwrites artifacts/<dataset>/models/baseline_mlp.pth)
python -m src.pipelines.centralized_training_pipeline
# Same commands for the second dataset
$env:FL_DATASET = "ciciot2023"; python -m src.pipelines.data_pipeline; Remove-Item Env:FL_DATASET
```
Result files are named `<kind>_<strategy>_<attack>_<NN>pct_s<seed>.csv` (or `..._clean_s<seed>.csv`); sensitivity runs add a tag such as `_alpha0p1` before the seed. The alpha study builds its client splits once in `artifacts/<dataset>/data_sweeps/` (git-ignored) with `prepare_non_iid_partitions.py`. Round CSVs are **appended to**: `run_experiments.py` removes the leftovers of an interrupted run before repeating it; when calling `run_experiment()` by hand, use a new `results_suffix`.
