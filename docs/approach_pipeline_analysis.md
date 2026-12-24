# Defence pipeline: how it works, what is weak, what is planned

> Last updated: 2026-12-21. Describes the code as it is now. Changes marked **Planned** are not implemented.

## 1. The pipeline in one paragraph
Each round the server receives 20 client models. It never trusts them equally. It limits how large any update can be, scores each client by how well its final layer agrees with the others, remembers that score over time, and gives low-scoring clients less weight in the average. No client can take more than a fixed share.

## 2. Steps (shown for the final-layer cosine score, strategy key `robust`, called RepCos in this repo; DuoTrust replaces steps 2-3, see section 4)
Code: `src/components/server/aggregator.py`. The class `TrustAggregator` runs these steps for every one of our defences; each defence only supplies its own scoring (steps 2-3).

| Step | Function | What it does | Why |
|---|---|---|---|
| 1 | `clipped_updates` | Takes each client's update (its weights minus the global model it received) and shrinks any update larger than the round's median size | Cosine similarity ignores size, so an attacker could otherwise send a huge update |
| 2 | `extract_final_layer`, `compute_layer_wise_cosine_similarity` | Takes the final layer of each update and compares every pair of clients | Early layers differ between honest clients with different traffic; the final layer is where a label attack must show |
| 3 | `compute_mad_scores` | For each client: median similarity to the others, turned into a robust z-score | The median and MAD are not thrown off by a few extreme clients |
| 4 | `update_ema` | Reputation = 0.9 x old reputation + 0.1 x new score. Scores below -3 count as -3 | Memory across rounds; the floor stops one bad round ruining a client |
| 5 | `temperature_scaled_softmax` | Turns reputations into weights that sum to 1 | Soft weighting, not accept/reject |
| 6 | `cap_keeping_ratios` | No client may exceed 1/(K - f), with f = 30% of K; the weight cut off is shared among the others in proportion to their weight | Limits the damage any single client can do |
| 7 | `apply_updates` | New global model = old global model + weighted average of the clipped updates | Produces the new global model |

Settings are in `config.yaml` under `defense`.

## 3. MSFT (strategy key `triage`)
Code: `triage_scores()` in `src/components/server/triage_aggregator.py`.

After step 3, clients scoring below -2 are "suspicious". If there are at least two, the server runs an SVD on only their final-layer vectors. Each suspicious client loses up to 2 more points, in proportion to how strongly it lines up with the group's main direction. A suspicious client can only lose score, never gain.

## 4. Other strategies
- `perclass` (`perclass_aggregator.py`): the final layer has one row of weights per traffic class. Steps 2-3 are run on each class row separately, each client keeps its worst row score, and those are put back on the MAD scale (`worst_row_scores()`). Aimed at label flipping, which changes only a few rows.
- `flippair` (`perclass_aggregator.py`): for every class s, a client's group mark (its row s is almost the same as its second closest client's row s, and unlike the typical client's) is multiplied by its pull mark (another of its rows moves toward class s's global row more than is usual this round). The largest product over the classes is the client's evidence; MAD turns it into a score.
- `combined_full` (`perclass_aggregator.py`), **DuoTrust, the main defence**: each client keeps the lower of two scores, the cosine + MAD score taken over the whole update (all layers) and the flip-pair score. The cosine score sees attacks that change the whole update (sign flip, Min-Max) and, through the hidden layers, part of label flipping; the flip-pair score sees label flipping.
- `combined` (`perclass_aggregator.py`): the earlier version, with the RepCos score (final layer only) in place of the whole-update score. Kept as an ablation.
- `perclass_ae`: the same, but an autoencoder scores each row by how badly it reconstructs it. The autoencoder trains a little every round on the rows of unflagged clients, after scoring.
- `ae` (`ae_scorer.py`): RepCos with the autoencoder scoring the whole final layer instead of cosine similarity.
- `ssfg`: RepCos with an SVD filter applied to all clients' final layers before step 2.
- `full_model_cosine`: RepCos scoring the whole model. It turned out as good as RepCos under sign flip and Min-Max and much better under label flip (`CLAUDE.md`, known issue 19), which is why DuoTrust uses it.
- `final_no_simplex`: RepCos without step 6. Ablation for the cap.
- Baselines: `fedavg`, `fedavg_uniform`, `trimmed_mean`, `krum`, `geomed`, `layerwise_cosine_krum`, `hra`, `lfighter`.

Our defences give every client the same starting weight, while `fedavg` weights by data size. Compare our defences against `fedavg_uniform`, otherwise the comparison mixes two effects.

## 5. Known weaknesses

1. **Label flipping was not detected by RepCos or `perclass`; `flippair`, `combined` and DuoTrust now recover most of the damage.** A flip changes only two rows of the final layer (the attacked class and the benign class), and flattening all rows into one vector hides that. Current numbers are in `CLAUDE.md`, known issue 3; the offline tests behind the flip-pair score are in `analysis/label_flip_offline/`.
2. **Honest clients get flagged.** After the change to scoring updates, RepCos flags about 0.5% of honest clients in clean runs; `perclass`, `flippair` and `combined` flag 1.4-4.4%, because they take the worst of several class scores. Clean macro F1 is not affected.
3. **MSFT looks in the wrong place for label flippers.** Its SVD stage only examines clients that already failed step 3. Label flippers pass step 3.
4. **The reputation floor limits MSFT.** Any score below -3 counts as -3, so the extra penalty only matters for clients scoring between -2 and -3.
5. **Only the final layer is checked.** An attacker who knows this could poison hidden layers and keep the final layer clean.
6. **Half or more attackers in a round cannot be handled.** With 20 of 50 clients sampled, the chance that at least 10 sampled clients are malicious is 1.4% at 30% attackers, 18.8% at 40% and 61.3% at 50%. In those rounds the median itself is controlled by attackers. This is a limit of any method that has no server data.

Weakness 2 and the RepCos number in weakness 1 were measured before the December 2026 fixes, on the old dataset. They must be measured again.

## 6. Planned changes
Source: the December 2026 literature review in `research/`. Change 1 is implemented; the others are not.

| # | Change | Targets weakness | Based on |
|---|---|---|---|
| 1 | **Implemented** (`perclass`, `perclass_ae`), but not yet effective, see weakness 1: score each class row of the final layer separately and use the worst one | 1, 3 | LFighter (Neural Networks 2023) |
| 2 | **Planned:** average each update with its nearest neighbours before scoring | 2 | Nearest Neighbor Mixing (ICML 2023) |
| 3 | **Planned:** lower reputation fast and raise it slowly; give flagged clients zero weight | trust-then-strike attacks | Several 2025-2026 preprints; needs an experiment, because it removes the floor in step 4 |
| 4 | **Planned:** state the breakdown point in the paper using the numbers in weakness 6 | 6 | Standard result |

The main contribution is DuoTrust (`combined_full`), decided on 2026-12-24 from the three-seed runs. Not planned for now: per-layer and frequency-domain checks, and time-series filtering.

## 7. Experiment plan
Run with `run_experiments.py`; summarise with `python -m src.pipelines.evaluation_pipeline`. So far only the centralized baselines are done.

- **Datasets:** `nf_ton_iot_v2` for everything; `ciciot2023` for the headline comparisons.
- **Done:** a centralized baseline per dataset, to know the ceiling: test macro F1 0.722 (`nf_ton_iot_v2`) and 0.686 (`ciciot2023`), from `baseline_metrics.csv`.
- **Attack check** (`--suite sanity`): each attack must clearly hurt `fedavg_uniform` at 30% attackers. Drop or retarget any that does not.
- **Main comparison** (`--suite main`): the baselines, RepCos and the per-class defences, each attack, 10% / 30% / 50% attackers, 3 to 5 seeds, 50 rounds with attacks from round 11.
- **Report:** macro F1 (mean and spread over the last rounds), recall on the attacked class, attack success rate, the share of malicious clients flagged, and the share of honest clients wrongly flagged.
- **Ablations** (`--suite ablation`, 30% attackers): final layer vs whole model, with and without the cap, MSFT, SSFG and the autoencoder.
- **Sensitivity** (`--suite sensitivity`): Dirichlet alpha 0.1 / 0.3 / 1.0, the main defence settings (EMA momentum, temperature, MAD threshold), label-flip rate, which class is relabelled, sign-flip scale, and the training choices (BatchNorm, gradient clipping). One setting changes at a time, at 30% attackers.
