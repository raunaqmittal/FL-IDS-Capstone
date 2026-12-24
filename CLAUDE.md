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
| Honest non-IID clients look malicious | Score each client's **update** (weights minus the global model), not its weights, with cosine similarity + MAD |
| Label flipping hides in two rows of the final layer | Read the final layer **one class row at a time** (the flip-pair score) and keep the lower of that and the whole-update cosine score (DuoTrust) |
| One client can dominate the average | A **cap** limits each client's weight (`cap_keeping_ratios()`) |
| Hard accept/reject bans noisy clients | **EMA reputation** + temperature softmax |

### Strategies
| Key | What it is | File in `src/components/server/` |
|---|---|---|
| `robust` | RepCos (Variant A): clip, cosine, MAD, EMA, softmax, cap | `aggregator.py` |
| `triage` | MSFT: RepCos + an SVD penalty for suspicious clients only (`triage_scores()`) | `triage_aggregator.py` |
| `ssfg` | Variant C: SVD filter on all clients | `ssfg_aggregator.py` |
| `perclass` | RepCos with cosine + MAD scored per class row of the final layer; each client judged by its worst row | `perclass_aggregator.py` |
| `perclass_ae` | Same, with an autoencoder scoring each class row instead of cosine | `perclass_aggregator.py` |
| `flippair` | **Best against label flip** (known issue 3): RepCos with the flip-pair score (`flip_pair_scores()`: a tight group against the majority on one class row, plus another row pulled toward that class) | `perclass_aggregator.py` |
| `combined` | Earlier version of DuoTrust: the lower of the `robust` score (final-layer cosine) and the `flippair` score. Kept as an ablation | `perclass_aggregator.py` |
| `combined_full` | **DuoTrust, the main contribution** (decided 2026-12-24): each client keeps the lower of the whole-update cosine score and the `flippair` score, so one defence covers label flip, sign flip and Min-Max. Better than `combined` under label flip on every seed, equal elsewhere (known issue 19) | `perclass_aggregator.py` |
| `ae` | Variant B: RepCos with cosine replaced by autoencoder reconstruction error | `ae_scorer.py` |
| `hra` | HRA 2026 competitor | `hra_aggregator.py` |
| `fedavg`, `fedavg_uniform`, `trimmed_mean`, `krum`, `geomed`, `layerwise_cosine_krum` | Baselines | `baselines.py` |
| `lfighter` | LFighter competitor (Jebreel et al., Neural Networks 2024), the closest published method to the flip-pair score: k-means on the two most-changed class rows of the final layer, one of the two groups dropped. Written from the authors' code | `baselines.py` |
| `full_model_cosine`, `final_no_simplex` | Ablations of RepCos | `ablation_aggregators.py` |

**Names (decided 2026-12-24).** Strategy keys never change, because result file names contain them. In tables, plots and the paper use (decided by the author; the paper presents DuoTrust as the defence, with no separate named base method and no comparison against one):

| Key | Paper name |
|---|---|
| `combined_full` (the main contribution) | **DuoTrust** |
| `flippair` | Ablation: DuoTrust with the flip-pair score only |
| `full_model_cosine` | Ablation: DuoTrust with the whole-update cosine score only |
| `robust` | Ablation: cosine score on the final layer only. "RepCos" is only this repo's internal name for it (called AL-CMT before; the journal paper, the old docs in `docs/archive/` and `docs/research/`, and the Ray campaign's paper scripts use that name). Do not use either name in the paper |
| `combined` | Ablation: the two scores with the cosine on the final layer only |

`fedavg` weights clients by data size; our defences weight them equally, so compare defences against `fedavg_uniform`.

All eleven of our defences subclass `TrustAggregator` in `aggregator.py`, which runs the shared steps: take each client's update (weights minus the global model), clip it to the median update norm, score, flag, EMA, weights (softmax, then a cap that keeps weight ratios), then new global model = old global model + weighted average of the clipped updates. A defence only overrides `score_clients()` (`final_no_simplex` also overrides `trust_weights()`, to drop the cap).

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

1. **Results so far, 50 rounds, `results/summary.csv` per dataset (148 and 144 rows):** on seeds 42, 43 and 44: label flip, sign flip and Min-Max at 30% attackers for every strategy except size-weighted `fedavg`; label flip at 10% and 50% for `fedavg_uniform`, `robust`, `flippair` and `combined`; clean runs of the five baselines and `robust`, `perclass`, `flippair`, `combined`. On seed 42 only: clean runs of the other strategies, backdoor for `fedavg_uniform`, `robust`, `flippair` and `combined`, and label flip with another class flipped for `flippair`. The sensitivity studies (seed 42, `fedavg_uniform` and `combined_full`) are in known issue 21. Convergence check (clean, seed 42, 100 rounds, files tagged `_clean_rounds100_s42`, setting `clean_rounds100` in `summary.csv`): mean macro F1 of rounds 41-50 against rounds 91-100 is 0.604 to 0.618 on `nf_ton_iot_v2` and 0.659 to 0.668 on `ciciot2023` for `fedavg_uniform`, and the same within 0.002 for DuoTrust, so 50 rounds is about 0.01 short of the plateau for both alike. Centralized test macro F1: 0.722 (`nf_ton_iot_v2`), 0.686 (`ciciot2023`). Results replaced along the way are summarised in `docs/archive/old_results.md` (their files were removed); `artifacts/ids2018_old_results/` holds the old leaky setups.
2. **Clean runs: our cosine defences cost almost nothing.** Clean macro F1, mean of seeds 42-44 (`nf_ton_iot_v2` / `ciciot2023`): `fedavg_uniform` 0.601 / 0.661, `robust` 0.599 / 0.659, `perclass` 0.598 / 0.659, `combined` 0.598 / 0.658, `flippair` 0.595 / 0.658. Honest clients flagged: `robust` 0.5% / 1.0%, `perclass` 3.5% / 1.7%, `flippair` 2.4% / 3.3%, `combined` 3.1% / 3.8%. Baselines: geometric median 0.587 / 0.659, trimmed mean 0.584 / 0.657, `layerwise_cosine_krum` 0.574 / 0.621, `hra` 0.541 / 0.638, Krum 0.470 / 0.605. The two autoencoder defences are lower on `nf_ton_iot_v2` (0.578-0.586, seed 42).
3. **Label flip (ddos relabelled as benign): `flippair` and `combined` recover most of the attacked class.** Attacked-class recall, mean of seeds 42-44 (`nf_ton_iot_v2` / `ciciot2023`): clean 0.93 / 0.80; undefended 0.72 / 0.49; `robust` 0.75 / 0.49; `perclass` 0.79 / 0.59; `combined` 0.88 / 0.69; `flippair` 0.91 / 0.74. The undefended run varies a lot between seeds (0.65-0.79 / 0.39-0.55); `flippair` does not (0.89-0.92 / 0.73-0.76). `combined` is behind `flippair` on `ciciot2023` on every seed (0.65-0.74); four other ways of combining the two scores were tried offline (`analysis/label_flip_offline/combined.py`) and each one that helps label flip loses the same on sign flip, so the lower-of-two rule stays. The rest of this entry is seed 42. At 10% attackers `flippair` gives 0.93 / 0.80 against 0.90 / 0.76. With another class flipped: Mirai on `ciciot2023` 0.79 to 0.99, password on `nf_ton_iot_v2` only 0.51 to 0.58 (that class is poorly learned even when clean, recall 0.65). `flippair` cuts the attackers' weight share from 0.31 to 0.17 / 0.14 but flags only 9-18% of them: it works through the weights, not the flags.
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
14. **`project_capped_simplex()` is no longer used by any defence** (kept with its tests). It shares what it cuts off the top weights equally among all clients, which hands weight back to distrusted ones: 14 honest clients and 6 with reputation -2 get 0.6% of the weight after the softmax and 13.5% after the projection. All our defences now use `cap_keeping_ratios()`. Effect measured on seed 42: neutral when clean, nothing for `robust`, label-flip recall 0.65 to 0.69 for `perclass` on `ciciot2023` and 0.70 to 0.74 for `flippair`. A trial with no cap at all gave `flippair` 0.92 / 0.79 (scratch runs, not kept); `final_no_simplex` is that variant for `robust`. DuoTrust with no cap was run for real on seed 42 (files tagged `_nocap`; cap against no cap, `nf_ton_iot_v2` / `ciciot2023`, last 10 rounds): label-flip recall 0.89 to 0.91 / 0.71 to 0.75; Min-Max macro F1 0.574 to 0.589 / 0.653 to 0.659; sign flip 0.577 to 0.541 / 0.653 to 0.658; clean 0.604 to 0.603 / 0.657 to 0.659; honest clients left with under 1% of the weight in a clean run 6% to 13% / 6% to 11%. Small gains except a loss on `nf_ton_iot_v2` sign flip, one seed, so the cap stays; offline version in `analysis/label_flip_offline/harder.py`.
15. **Sign flip and Min-Max: `robust` and `combined` defend, `flippair` alone does not** (macro F1, mean of seeds 42-44 with the spread between seeds in brackets, `nf_ton_iot_v2` / `ciciot2023`). Sign flip: undefended 0.561 (0.030) / 0.638 (0.012), `robust` 0.589 (0.002) / 0.653 (0.002), `perclass` 0.587 (0.003) / 0.653 (0.004), `combined` 0.589 (0.003) / 0.650 (0.001), `flippair` 0.566 (0.028) / 0.648 (0.001). Min-Max: undefended 0.575 (0.012) / 0.639 (0.015), `robust` 0.586 (0.004) / 0.649 (0.005), `combined` 0.586 (0.003) / 0.647 (0.005), `flippair` 0.580 (0.005) / 0.647 (0.006), `perclass` 0.570 (0.008) / 0.638 (0.015). The defences' main gain is stability: the undefended score depends on the seed (sign flip on `nf_ton_iot_v2`: 0.527, 0.585, 0.569), theirs does not. On `ciciot2023` `flippair` is within 0.005 of `robust` and `combined`, so the heading holds clearly only on `nf_ton_iot_v2` sign flip. `combined` flags the most honest clients (3.3% / 5.6% under Min-Max, three-seed mean).
16. **The Gemini report's top suggestion did not work on real updates** (`docs/archive/false-positive-research.md`, Rank 1 triple-product score): AUC about 0.5 even with the true class pair given. One part of it is kept in `flippair` (a row moving toward another class's global row). Replacing MAD by the Qn scale changed flag rates by under 1 point. Tested offline on recorded updates of seed 42.
17. **Backdoor is not defended by anything** (seed 42): success rate 0.96 / 0.99 undefended, `robust` 0.90 / 0.99, `flippair` 0.96 / 0.99, `combined` 0.94 / 0.99, DuoTrust (`combined_full`) 0.96 / 1.00.
18. **At 50% attackers no defence helps** (label flip, attacked-class recall, mean of seeds 42-44): undefended 0.42 / 0.20, `flippair` 0.43 / 0.17, `combined` 0.33 / 0.22, `robust` 0.30 / 0.18, DuoTrust (`combined_full`) 0.42 / 0.27. Attackers are then about half of the sampled clients, so they are no longer the minority our scores look for. All our defences assume attackers are a minority; the cap is set for at most 30%. At 10% the three-seed recall is 0.91 / 0.76 undefended, 0.93 / 0.80 for `flippair`, 0.93 / 0.79 for `combined` and 0.93 / 0.80 for DuoTrust.
19. **The `full_model_cosine` ablation is as good as `combined`** (30% attackers, mean of seeds 42-44). Label-flip recall 0.89 / 0.68 against `combined` 0.88 / 0.69; sign flip macro F1 0.593 / 0.652 against 0.589 / 0.650; Min-Max 0.587 / 0.650 against 0.585 / 0.647; and it flags fewer honest clients (0.0-0.8% against 0.8-5.6%). It is `robust` with the cosine taken over the whole update instead of the final layer, so the claim that scoring only the final layer is better is not supported by these runs. Why (`analysis/label_flip_offline/full_layers.py`, seed 42): the final layer is 6% / 3% of the update, so the whole-model cosine is really a hidden-layer cosine, and under label flip the hidden layers separate attackers (AUC 0.76 / 0.79 without the final layer) while the flat final-layer cosine does not (0.49 / 0.38): a flipper changes two class rows and its other rows still agree with honest clients. The flip-pair score on the final layer is still the sharper detector (AUC 0.91 / 0.96, known issue 16's recordings). Its clean run has one seed (0.608 / 0.657). Pairing the flip-pair score with the whole-model score instead of the `robust` score was tested offline only (`pairing.py`): simulated attacker weight share under label flip 0.187 to 0.174 / 0.178 to 0.150, sign flip and Min-Max within 0.015, clean honest flags 3.8% to 4.0% / 4.6% to 5.1%. The real runs agree: `combined_full` (three seeds) gives label-flip recall 0.90 / 0.72 against `combined` 0.88 / 0.69 and `flippair` 0.91 / 0.74, and is above `combined` on all six seed-and-dataset pairs; sign flip 0.588 / 0.651, Min-Max 0.586 / 0.648, clean 0.600 / 0.658, honest clients flagged 0.6% to 4.2%.
20. **Competitors under attack** (30% attackers, macro F1, mean of seeds 42-44). Krum, trimmed mean, geometric median, `layerwise_cosine_krum` and `hra` are all below plain averaging under Min-Max (for example `nf_ton_iot_v2`: 0.575 undefended, trimmed mean 0.499, geometric median 0.465, `hra` 0.438, Krum 0.383) and at or below it under label flip and sign flip, except `layerwise_cosine_krum` under sign flip on `nf_ton_iot_v2` (0.575 against 0.561; DuoTrust 0.588, and on seed 43 the two tie at 0.587 / 0.586). Its other three-seed numbers after the clipping fix of 2026-12-24 (known issue 22): label-flip recall 0.44 / 0.43, Min-Max 0.486 / 0.602, sign flip on `ciciot2023` 0.632. Krum keeps label-flip recall on `ciciot2023` (0.75) but at a macro F1 of 0.598. The older variants `triage` and `ssfg` score like `robust`; `ae` and `perclass_ae` are below plain averaging. **LFighter** (`lfighter`, added 2026-12-24) does not defend here: label-flip recall 0.75 / 0.48 against 0.72 / 0.49 undefended and 0.90 / 0.72 for DuoTrust, and its macro F1 is below plain averaging in every setting (clean 0.586 / 0.656, label flip 0.569 / 0.624, sign flip 0.557 / 0.607, Min-Max 0.552 / 0.636). DuoTrust is above it on recall under label flip and on macro F1 under all three attacks on all six seed-and-dataset pairs (last 10 rounds). Why (`analysis/label_flip_offline/lfighter_check.py`, recorded updates of seed 42, rounds 11-50): its rule "the two class rows that changed most are the flipped pair" picks the true pair (benign, ddos) in 0 of 40 rounds on both datasets; it picks rare classes instead (backdoor and ransomware on `nf_ton_iot_v2`; BruteForce, Mirai and Web on `ciciot2023`). It then drops 42% / 46% of attackers and 26% / 28% of honest clients, and 35% / 30% of honest clients in a clean run. Given the true pair, its k-means step drops 94% / 100% of attackers and 5% / 0% of honest clients, so the clustering is sound and the pair selection is what fails. The flip-pair score needs no pair selection: it scores every class row.
21. **Sensitivity studies** (seed 42, 30% attackers, one setting changed at a time, no defence to DuoTrust, `nf_ton_iot_v2` / `ciciot2023`; label-flip numbers are attacked-class recall). Default for comparison: 0.65 to 0.89 / 0.55 to 0.72. **Non-IID alpha:** 1.0: 0.67 to 0.91 / 0.51 to 0.75; 0.3: 0.84 to 0.88 / 0.46 to 0.51; 0.1: 0.82 to 0.79 / 0.61 to 0.67. DuoTrust weakens as clients get more different: attackers flagged fall from 33% / 46% at alpha 1.0 to 3% / 2% at 0.1, and at 0.1 on `nf_ton_iot_v2` it is below no defence. **Flip rate:** 0.25: 0.93 to 0.93 / 0.79 to 0.80; 0.5: 0.92 to 0.93 / 0.77 to 0.78; 0.75: 0.88 to 0.92 / 0.74 to 0.77. A partial flip does little damage, so there is little to recover. **Flipped class:** on `ciciot2023` all seven attack classes gain (BruteForce 0.20 to 0.28, DoS 0.47 to 0.63, Mirai 0.79 to 0.99, Recon 0.39 to 0.55, Spoofing 0.38 to 0.48, Web 0.31 to 0.38). On `nf_ton_iot_v2`: injection 0.39 to 0.59, scanning 0.63 to 0.79, xss 0.57 to 0.77, password 0.51 to 0.57; no gain for dos (0.54 to 0.48) and mitm (0.60 to 0.59); backdoor and ransomware have recall 0 with or without the defence (too few rows, known issue 6). **Sign-flip scale** (macro F1): at scale 2 no defence drops to 0.295 / 0.484, at 5 and 10 it collapses (0.005 / 0.035); DuoTrust stays at 0.579-0.590 / 0.651-0.654 at every scale. **Defence settings** (DuoTrust only): EMA 0.5 / 0.8 / 0.95 give 0.81, 0.88, 0.88 / 0.72, 0.73, 0.72; temperature 0.5 / 1 / 5 give 0.86, 0.88, 0.89 / 0.68, 0.71, 0.74; flag threshold -2 / -4 give 0.88, 0.88 / 0.72, 0.72 with honest clients flagged 3.8%, 0.4% / 4.2%, 0.0%. Only EMA 0.5 on `nf_ton_iot_v2` moves the result much. **Training options:** gradient clipping 0.66 to 0.89 / 0.61 to 0.74. With BatchNorm DuoTrust flags 18% / 12% of honest clients and gives 0.78 to 0.75 / 0.47 to 0.59 (with gradient clipping too: 0.77 to 0.75 / 0.45 to 0.60), so LayerNorm stays the default. One seed each, so small differences are not reliable.
22. **Two baselines differ from their papers** (checked against the arXiv text on 2026-12-24; not fixed). **HRA** (Sheikhi, Kostakos and Loven, arXiv 2509.18044): the paper scores each client by its raw distance to the geometric median with fixed thresholds (reported as 3 and 7, for a logistic-regression model), has no clipping, and does not state its reputation momentum or starting reputation. Ours divides the distance by the round's largest distance and uses 0.3 / 0.7 of it (so the farthest client always gets weight 0, known issue 11), clips models to the median norm, and uses momentum 0.9 with starting reputation 0. So `hra` is an adaptation, not the original, and known issue 11's "original form" only means "not update-based". **Layerwise cosine Krum** (Garcia-Marquez et al., arXiv 2503.21244): fixed and rerun on 2026-12-24. It was missing the clipping of the chosen layer update to that layer's median norm; with it the baseline matches the authors' code (github.com/ari-dasci/S-layerwise_cosine_aggregation, `aggregators.py`: updates not weights, one layer per parameter array, cosine distance not squared), except that we assume 6 attackers of 20 where their default is 1. The fix changed little (old numbers in `docs/archive/old_results.md`). State the HRA adaptation and the value 6 in the paper. `lfighter` was written from the authors' code.

## Tests
`python -m pytest` is safe and green (182 tests). Tests use synthetic data and `tmp_path`; only `test_labels.py` reads a real shard (read-only). Shared fixtures are in `tests/conftest.py`, which also excludes `test_50_client_simulation.py` (a CLI runner).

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
