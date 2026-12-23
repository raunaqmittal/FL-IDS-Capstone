# FL-IDS: technical reference

> Last updated: 2026-12-21. Module-by-module description of the code as it is now.
> For working rules and known issues see `CLAUDE.md`. For how the defence works see `approach_pipeline_analysis.md`.

## 1. Summary
50 simulated IoT gateways train an MLP intrusion detector with Federated Learning. Some are malicious. The server scores each update from its weights alone and down-weights suspicious clients.

- Stack: PyTorch, Flower (`flwr`), NumPy, SciPy, scikit-learn, pandas, pyarrow.
- Main metric: macro F1.
- Centralized reference scores exist for both datasets (test macro F1 0.722 and 0.686). Federated results at 50 rounds are in each dataset's `results/summary.csv`; results replaced along the way are summarised in `docs/archive/old_results.md`.

## 2. Settings (`src/configs/config.yaml`)

| Block | Key values |
|---|---|
| `model` | hidden layers 256, 128, 64; dropout 0.2; `normalization` "layernorm" (or "batchnorm"). `input_dim` and `num_classes` are placeholders, replaced from the dataset's `meta.json` |
| `federated` | 50 clients, 20 per round, 50 rounds, 3 local epochs, Adam, learning rate 0.001, batch 512, `gradient_clip_norm` off by default |
| `data` | `dataset` (default `nf_ton_iot_v2`), Dirichlet alpha 0.5, client validation share 0.2, seed 42 |
| `datasets` | per dataset: `benign_class`, `flip_source_class`, optional `max_rows_per_class` (200,000), backdoor `trigger_feature_idx` and `trigger_values` |
| `attack` | `attacker_ratio` (0 by default), `attack_start_round` 11, `attack_type`, backdoor trigger settings, `lie_z_clip` 2.0, `label_flip_rate` 1.0, `sign_flip_scale` 1.0. The backdoor trigger (`trigger_feature_idx`, `trigger_values`) is set per dataset under `datasets` |
| `defense` | `mad_threshold` -3, `max_byzantine_fraction` 0.3, `ema_momentum` 0.9, `temperature` 2.0, `triage_soft_threshold` -2, `triage_svd_penalty` 2.0, `svd_keep_ratio` 0.9, `initial_reputation` 0, `ae_hidden_factor` 4, `ae_train_epochs` 5, `hra_t_low` 0.3, `hra_t_high` 0.7 |
| `centralized` | 50 epochs, batch 256, learning rate 0.001, weight decay 1e-5, class-weight cap 10 |

Every key in the file is read by the code. The client's weight decay (1e-5) and class-weight cap (10) are set in `training_pipeline._make_client()`.

`src/configs/config.py` loads the file, applies the `FL_DATASET` environment variable if set, and copies `input_dim`, `num_classes`, `source_class` and `target_class` from `artifacts/<dataset>/preprocessed/meta.json`.

`src/configs/paths.py` defines `RAW_DIR` (shared) and, per dataset, `DATA_DIR`, `PREPROCESSED_DIR`, `MODELS_DIR`, `RESULTS_DIR`, `PLOTS_DIR` under `artifacts/<dataset>/`.

## 3. Data

### 3.1 Loaders: `src/components/data/data_loader.py`
Each writer produces one file, `artifacts/raw/<dataset>_raw.parquet`, with feature columns and a text `Label` column. Identifier columns are dropped here.

| Function | Source | Dropped |
|---|---|---|
| `write_nf_ton_iot_v2` | CSV downloaded by hand into `artifacts/raw/TON IoT/data/` | IP addresses, ports, `DNS_QUERY_ID`, binary `Label` (`Attack` becomes the label) |
| `write_ciciot2023` | Kaggle, 169 CSV files | nothing; 34 labels are mapped to 8 families by `ciciot2023_family()` |

### 3.2 Pipeline: `src/pipelines/data_pipeline.py`
`build_dataset(get_col, columns, labels, seed, max_rows_per_class)` reads one column at a time, so large datasets fit in memory. Order:

1. Hash every row over all columns. Drop repeated header rows, rows whose features appear with more than one label, and duplicates.
2. Optionally cap each class at `max_rows_per_class`.
3. Split 70 / 10 / 20 into train / validation / test, stratified by class.
4. On training rows only: medians for missing values, one 0/1 column per value of short text columns, variance filter and correlation filter (above 0.95) on a 1-million-row sample, mean and standard deviation for scaling.
5. Scale, then clip to +-10 (`CLIP_SD`).
6. Remove validation and test rows that became identical to a training row after feature selection.

`run_data_pipeline()` saves `label_encoder.pkl`, `feature_cols.pkl`, `scaler.pkl`, `meta.json`, `val_set.npz`, `test_set.npz`, then partitions the training rows.

### 3.3 Other data files
- `data_preprocessor.py`: `variance_filter`, `correlation_filter`.
- `data_partitioner.py`: `partition_iid`, `partition_non_iid` (Dirichlet), `save_partitions` (each client split 80/20 into `X_train`, `y_train`, `X_val`, `y_val`), `load_partition`, `run_partitioning`. Functions accept an optional folder, alpha, seed and mode.
- `torch_dataset.py`: `make_dataloader`.

### 3.4 Built datasets

| | `nf_ton_iot_v2` | `ciciot2023` |
|---|---|---|
| Raw rows | 16,940,496 | 46,686,579 |
| Unique rows | 1,034,305 | 28,098,546 |
| Train / val / test | 657,881 / 91,237 / 182,228 | 866,524 / 123,712 / 247,410 |
| Features / classes | 34 / 10 | 37 / 8 |
| Smallest training class | backdoor, 82 rows | BruteForce, 9,144 rows |

## 4. Model: `src/components/model/model.py`
`MLPClassifier(input_dim, hidden_dims, num_classes, dropout_rate=0.2, normalization="layernorm")`. Each hidden layer is Linear, normalisation, LeakyReLU, Dropout. `"batchnorm"` is available as an option. `get_model_parameters` and `set_model_parameters` convert between the model and the list of NumPy arrays Flower uses.

## 5. Client

### 5.1 `src/components/client/client.py`
- `class_weights(y, num_classes, cap)`: balanced class weights, capped; classes the client does not hold get weight 1.
- `FLIDSClient.fit()`: loads the global model, trains locally with class-weighted loss, optional gradient clipping, and applies single-client attacks when `is_poisoned` and the round has reached `attack_start_round`.
- `FLIDSClient.evaluate()`: returns loss, accuracy and the full confusion matrix as `cm_<true>_<pred>` entries.

Client config keys: `device`, `local_epochs`, `lr`, `weight_decay`, `num_classes`, `weight_cap`, `gradient_clip_norm`, `seed`, `is_poisoned`, `attack_type`, `attack_start_round`, `source_classes` (or `source_class`), `target_class`, `label_flip_rate`, `sign_flip_scale`, `trigger_feature_idx`, `trigger_values`, `inject_ratio`, `scale_to_benign_norm`.

### 5.2 Attacks

| Attack | Where | What it does |
|---|---|---|
| `label_flip` | client | Relabels the source class(es) as the target class during training |
| `sign_flip` | client | Sends global - scale x (local - global) |
| `backdoor` | client | Adds trigger-stamped rows labelled benign; can rescale its model to the global model's size |
| `both` | client | Label flip and backdoor together |
| `lie` | pipeline | All sampled attackers send mean + z x std of their own honest updates |
| `min_max`, `min_sum` | pipeline | mean - gamma x std, with the largest gamma that stays inside the benign spread |

"Pipeline" attacks need several attackers' updates, so they are applied by `apply_colluding_attack()` in `training_pipeline.py`. The maths is in `src/components/client/attacker.py`.

## 6. Server: `src/components/server/`

| File | Contents |
|---|---|
| `aggregator.py` | Shared helpers (`clip_to_median_norm`, `extract_final_layer`, `compute_layer_wise_cosine_similarity`, `compute_mad_scores`, `update_ema`, `temperature_scaled_softmax`, `cap_keeping_ratios`, `project_capped_simplex` (no longer used)). `clipped_updates()` (each client's weights minus the global model, clipped to the median update norm) and `apply_updates()` (old global model + weighted average of the updates). `TrustAggregator`: the base class of all our defences; its `aggregate_fit()` runs `clipped_updates()`, `score_clients()` on those updates, flag, EMA, `trust_weights()`, `apply_updates()`, and keeps `last_flagged` / `last_weights` for the detection log. `RobustFLIDSStrategy` (RepCos), which also has the constructor overrides, `telemetry_dir` and Flower sampling methods the Ray runner needs |
| `triage_aggregator.py` | `triage_scores()` and `TriageAggregator` (MSFT) |
| `ssfg_aggregator.py` | `_spectral_filter()` and `SSFGAggregator` |
| `ablation_aggregators.py` | `FullModelCosineAggregator` (scores the whole model), `FinalLayerNoSimplexAggregator` (RepCos with `trust_weights()` returning the plain softmax) |
| `hra_aggregator.py` | `HRABaseline`, the competitor. Not a `TrustAggregator`: it has its own reputation formula. Also keeps `last_flagged` / `last_weights` |
| `baselines.py` | `FedAvgBaseline` (with `uniform` option), `FedTrimmedMeanBaseline` (trims `max_byzantine_fraction` of the clients per side), `KrumBaseline`, `GeoMedianBaseline`, `LayerwiseCosineKrumBaseline`, `get_baseline_strategy()` |
| `perclass_aggregator.py` | `PerClassAggregator` (key `perclass`): cosine + MAD on every class row of the final layer, each client judged by its worst row (`worst_row_scores()`). `PerClassAEAggregator` (key `perclass_ae`): the same with an autoencoder scoring the rows `FlipPairAggregator` (key `flippair`): `flip_pair_scores()` `CombinedAggregator` (key `combined`): the lower of the RepCos score and the flip-pair score `CombinedFullAggregator` (key `combined_full`, **DuoTrust, the main defence**): the lower of the whole-update cosine score and the flip-pair score |
| `ae_scorer.py` | `AEScorer` and `AEAggregator` (key `ae`): RepCos with the cosine step replaced by autoencoder reconstruction error on each client's final-layer deviation from the round median. The autoencoder scores first, then trains on the unflagged clients |
| `server.py` | `get_initial_parameters()` (seeded random weights) and `server_evaluate_fn()` (scores the global model on `test_set.npz`) |

## 7. Evaluation: `src/components/evaluation/evaluator.py`
`compute_metrics` (accuracy, macro F1, weighted F1, mean per-class false-positive rate, confusion matrix), `save_metrics_table` (per-class precision, recall, F1), `backdoor_success_rate` (uses `compute_asr`), `log_round_results`, `log_trust_scores`, `log_client_detection`.

## 8. Pipelines: `src/pipelines/`

| File | What it does |
|---|---|
| `data_pipeline.py` | Section 3.2 |
| `centralized_training_pipeline.py` | Trains the MLP on all clients' training rows. Chooses the best epoch on `val_set.npz`, reports the test score once, saves `baseline_mlp.pth`. A reference only |
| `training_pipeline.py` | The federated loop, without Ray. `run_experiment(results_suffix, strategy_name, seed)`: sample 20 clients, train each, apply colluding attacks, aggregate, score on the test set, append to `round_results<suffix>.csv` (accuracy, macro F1, weighted F1, false-positive rate, `attacked_class_recall` for the label-flip source class, `aggregation_seconds`, and `asr` in backdoor runs), `trust_scores<suffix>.csv` and, for our defences, `client_detection<suffix>.csv` (is malicious, flagged, weight per sampled client). After the last round it writes `metrics<suffix>.csv` and saves the final model. The seed sets the starting weights, the malicious clients, the sampling and the training randomness; the client data split does not change |
| `evaluation_pipeline.py` | `summarise()` reads every finished run of the current dataset and writes `summary.csv`: per strategy and setting, the mean over seeds of macro F1 (last 5 rounds), accuracy, macro precision and recall, weighted F1, false-positive rate, recall of the attacked class, backdoor success rate, the share of attackers and of honest clients flagged, and the mean aggregation time per round. `plot_f1_curves()` writes one macro-F1-per-round plot per setting |

## 9. Running experiments
- `run_experiments.py --suite <suite>`: the experiment runner. Suites: `baseline` (centralized), `clean` (all 18 strategies, no attackers), `sanity` (`fedavg_uniform`, each attack at 30%), `main` (6 baselines + `robust`, `perclass`, `perclass_ae`, `flippair`, `combined`, `combined_full`; each attack; 10/30/50%), `ablation` (the other defences at 30%), `sensitivity` (`fedavg_uniform`, `robust`, `combined_full` at 30% attackers, one setting changed at a time: Dirichlet alpha 0.1 / 0.3 / 1.0, EMA momentum, temperature, MAD threshold, label-flip rate, which class is relabelled, sign-flip scale, BatchNorm and gradient clipping; choose with `--studies`). Options `--datasets`, `--seeds`, `--attacks`, `--ratios`, `--studies`, `--workers` (experiments run at the same time). Each run is its own process; finished runs are skipped. Files are named `<kind>_<strategy>_<attack>_<NN>pct_s<seed>.csv`.
- `tests/test_50_client_simulation.py`: a command-line runner using Flower's Ray simulation, for `fedavg` and `robust` only. Writes a folder per run with `rounds.csv`, class and family metrics, confusion matrices, `summary.json`. Needs Ray, which is not installed: on the new datasets it has only been checked up to the point where Ray starts.
- `run_refined_queue.py`, `run_gpu_queue.ps1`: a campaign for the Ray runner. Its label-flip targets are the current dataset's classes, and it writes to `artifacts/<dataset>/results/<date>/`.

The two runners start, attack and score differently, so their numbers cannot be compared.

## 10. Tests
`python -m pytest` runs 164 tests on synthetic data. `tests/conftest.py` holds shared fixtures and excludes the Ray runner. Only `test_labels.py` reads a real shard, read-only.

## 11. History
- April to July 2026: built on CIC-IDS2017, then CSE-CIC-IDS2018.
- December 2026: audit found duplicate rows shared between train and test, a baseline chosen on the test set, FL starting from that baseline, and several attacks and defences not working as intended. All fixed. Datasets replaced by NF-ToN-IoT-v2 and CICIoT2023. Old results are in `artifacts/ids2018_old_results/`.
