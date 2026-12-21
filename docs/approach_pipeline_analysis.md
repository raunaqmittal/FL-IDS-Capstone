# Defence pipeline: how it works, what is weak, what is planned

> Last updated: 2026-12-21. Describes the code as it is now. Planned changes are marked **Planned** and are not implemented.

## 1. The pipeline in one paragraph
Each round the server receives 20 client models. It never trusts them equally. It limits how large any update can be, scores each client by how well its final layer agrees with the others, remembers that score over time, and gives low-scoring clients less weight in the average. No client can take more than a fixed share.

## 2. Steps (AL-CMT, strategy key `robust`)
Code: `src/components/server/aggregator.py`.

| Step | Function | What it does | Why |
|---|---|---|---|
| 1 | `clip_to_median_norm` | Shrinks any update larger than the round's median size | Cosine similarity ignores size, so an attacker could otherwise send a huge update |
| 2 | `extract_final_layer`, `compute_layer_wise_cosine_similarity` | Takes the final layer's weights and compares every pair of clients | Early layers differ between honest clients with different traffic; the final layer is where a label attack must show |
| 3 | `compute_mad_scores` | For each client: median similarity to the others, turned into a robust z-score | The median and MAD are not thrown off by a few extreme clients |
| 4 | `update_ema` | Reputation = 0.9 x old reputation + 0.1 x new score. Scores below -3 count as -3 | Memory across rounds; the floor stops one bad round ruining a client |
| 5 | `temperature_scaled_softmax` | Turns reputations into weights that sum to 1 | Soft weighting, not accept/reject |
| 6 | `project_capped_simplex` | No client may exceed 1/(K - f), with f = 30% of K | Limits the damage any single client can do |
| 7 | weighted average | Combines all layers of all models with those weights | Produces the new global model |

Settings are in `config.yaml` under `defense`.

## 3. MSFT (strategy key `triage`)
Code: `triage_scores()` in `src/components/server/triage_aggregator.py`.

After step 3, clients scoring below -2 are "suspicious". If there are at least two, the server runs an SVD on only their final-layer vectors. Each suspicious client loses up to 2 more points, in proportion to how strongly it lines up with the group's main direction. A suspicious client can only lose score, never gain.

## 4. Other strategies
- `ssfg`: AL-CMT with an SVD filter applied to all clients' final layers before step 2.
- `full_model_cosine`: AL-CMT scoring the whole model. Ablation for the "final layer only" choice.
- `final_no_simplex`: AL-CMT without step 6. Ablation for the cap.
- Baselines: `fedavg`, `fedavg_uniform`, `trimmed_mean`, `krum`, `geomed`, `layerwise_cosine_krum`, `hra`.

Our defences give every client the same starting weight, while `fedavg` weights by data size. Compare our defences against `fedavg_uniform`, otherwise the comparison mixes two effects.

## 5. Known weaknesses

1. **Label flipping is barely detected.** In the old runs AL-CMT flagged about 2% of label-flipping clients. Likely reason: a flip changes only two rows of the final layer (the attacked class and the benign class). Flattening all rows into one vector hides that change among the unaffected rows.
2. **Honest clients get flagged.** About 10% of honest clients were flagged in clean rounds in the old runs, because clients holding rare classes send unusual but honest updates.
3. **MSFT looks in the wrong place for label flippers.** Its SVD stage only examines clients that already failed step 3. Label flippers pass step 3.
4. **The reputation floor limits MSFT.** Any score below -3 counts as -3, so the extra penalty only matters for clients scoring between -2 and -3.
5. **Only the final layer is checked.** An attacker who knows this could poison hidden layers and keep the final layer clean.
6. **Half or more attackers in a round cannot be handled.** With 20 of 50 clients sampled, the chance that at least 10 sampled clients are malicious is 1.4% at 30% attackers, 18.8% at 40% and 61.3% at 50%. In those rounds the median itself is controlled by attackers. This is a limit of any method that has no server data.

Weaknesses 1 and 2 were measured before the December 2026 fixes, on the old dataset. They must be measured again.

## 6. Planned changes
Source: the December 2026 literature review in `research/`. None of these is implemented.

| # | Change | Targets weakness | Based on |
|---|---|---|---|
| 1 | **Planned:** score each class row of the final layer separately and use the worst one | 1, 3 | LFighter (Neural Networks 2023) |
| 2 | **Planned:** average each update with its nearest neighbours before scoring | 2 | Nearest Neighbor Mixing (ICML 2023) |
| 3 | **Planned:** lower reputation fast and raise it slowly; give flagged clients zero weight | trust-then-strike attacks | Several 2025-2026 preprints; needs an experiment, because it removes the floor in step 4 |
| 4 | **Planned:** state the breakdown point in the paper using the numbers in weakness 6 | 6 | Standard result |

Change 1 would replace the SVD stage as the main contribution. Not planned for now: per-layer and frequency-domain checks, and time-series filtering.

## 7. Experiment plan
Nothing below has been run on the new datasets.

- **Datasets:** `nf_ton_iot_v2` for everything; `ciciot2023` for the headline comparisons.
- **First:** a centralized baseline per dataset, to know the ceiling.
- **Attack check:** each attack must clearly hurt `fedavg_uniform` at 30% attackers. Drop or retarget any that does not.
- **Main comparison:** all strategies, each attack, 10% / 30% / 50% attackers, at least 5 seeds.
- **Report:** macro F1 (mean and spread over the last rounds), recall on the attacked class, attack success rate, the share of malicious clients flagged, and the share of honest clients wrongly flagged.
- **Ablations:** final layer vs whole model, with and without the cap, with and without the new per-class scoring.
- **Sensitivity:** Dirichlet alpha 0.1 / 0.3 / 1.0, and the main defence settings.
