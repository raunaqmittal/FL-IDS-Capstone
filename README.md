# FL-IDS: Byzantine-Robust Federated Intrusion Detection for IoT

A final-year capstone and research project. 50 simulated IoT gateways train a small intrusion-detection model together with Federated Learning. Some gateways are malicious, and the server must limit the damage they do, using only the model weights it receives.

> **Status (2026-12-21):** the code and both datasets are ready, and the data is leak-free. Centralized reference scores exist for both datasets; **no final federated results exist yet.** Everything measured before December 2026 used a dataset with duplicate rows shared between training and test data, and is kept only as a record in `artifacts/ids2018_old_results/`.

## How it works

- **Clients:** 50 gateways, 20 sampled per round, 50 rounds. Each trains an MLP (256, 128, 64, LayerNorm) on its own traffic for 3 local epochs. Data is split non-IID with a Dirichlet distribution (alpha 0.5).
- **Server:** receives weights only. It holds no data for scoring clients.
- **Attackers:** 10% to 50% of clients. Attacks: label flip, sign flip, backdoor, LIE, Min-Max and Min-Sum. Attackers behave honestly for the first 10 rounds.
- **Main metric:** macro F1, because the classes are imbalanced.

### The defence (DuoTrust), run every round on the server
1. Take each client's update (its weights minus the global model) and clip it to the median size of the round.
2. Score each client twice. Cosine score: compare the whole updates with cosine similarity and turn each client's similarity into a robust score (MAD z-score). Flip-pair score: read the final classification layer one class row at a time and look for the two marks a label flipper leaves (a tight group against the other clients on one row, and another row pulled toward that class).
3. Keep the lower of the two scores for each client.
4. Update a long-term reputation per client (exponential moving average).
5. Turn reputations into weights (softmax), and cap any single client's weight. What the cap cuts off is shared among the other clients in proportion to their weight.
6. Add the weighted average of the clipped updates to the global model.

The other strategies of ours are ablations and earlier versions that change only steps 2-3, the scoring:
- **Per-class** (`perclass`): scores each class row of the final layer separately and judges a client by its worst row. `perclass_ae` does the same with an autoencoder in place of cosine similarity.
- **One score only:** `full_model_cosine` (the cosine score alone), `flippair` (the flip-pair score alone), `robust` (the cosine score on the final layer only). `combined` uses both scores with the cosine on the final layer only.
- **MSFT** (`triage`): clients with a low score get an extra penalty based on an SVD of their final-layer vectors.
- **Autoencoder** (`ae`) and **SSFG** (`ssfg`): an autoencoder, or an SVD filter, in place of plain cosine similarity.

Details and known weaknesses: [docs/approach_pipeline_analysis.md](docs/approach_pipeline_analysis.md).

## Datasets

| Name | Role | Train / val / test rows | Features | Classes |
|---|---|---|---|---|
| `nf_ton_iot_v2` | Main | 657,881 / 91,237 / 182,228 | 34 | 10 |
| `ciciot2023` | Second: traffic from real IoT devices | 866,524 / 123,712 / 247,410 | 37 | 8 attack families |

The data pipeline removes duplicate rows, splits 70/10/20, and only then fits the scaler and feature filters, on training rows only. No row appears in two splits.

Choose a dataset with `data.dataset` in [src/configs/config.yaml](src/configs/config.yaml), or for one run with the `FL_DATASET` environment variable.

## Strategies

| Key | What it is |
|---|---|
| `fedavg` | Plain averaging, weighted by client data size |
| `fedavg_uniform` | Plain averaging with equal weights. The fair no-defence comparison for our methods |
| `trimmed_mean`, `krum`, `geomed`, `layerwise_cosine_krum` | Classical robust baselines |
| `lfighter` | LFighter, a published defence against label flipping |
| `hra` | Hybrid Reputation Aggregation, a recent competitor |
| `combined_full` | **DuoTrust (ours, main defence):** each client keeps the lower of the whole-update cosine score and the flip-pair score |
| `full_model_cosine`, `flippair` | Ablations: DuoTrust with one of its two scores only |
| `robust`, `combined` | Ablations: the cosine score taken on the final layer only, alone and with the flip-pair score |
| `final_no_simplex` | Ablation: no weight cap (final-layer cosine score) |
| `perclass`, `perclass_ae` | Earlier versions: each class row scored with cosine similarity or an autoencoder, each client judged by its worst row |
| `triage` | Earlier version (MSFT): an SVD penalty for suspicious clients |
| `ssfg`, `ae` | Earlier versions: an SVD filter, or an autoencoder in place of cosine similarity |

## Quick start (Windows)

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Tests (safe: they use synthetic data)
python -m pytest -q

# Build the default dataset. NF-ToN-IoT-v2 must first be downloaded by hand into
# artifacts/raw/TON IoT/data/ (link in src/components/data/data_loader.py).
python -m src.pipelines.data_pipeline

# Build the second dataset (downloads from Kaggle automatically; a large download)
$env:FL_DATASET = "ciciot2023"; python -m src.pipelines.data_pipeline; Remove-Item Env:FL_DATASET

# Experiments, on both datasets. Finished runs are skipped, so a command can be repeated.
# Add --workers 3 to run three experiments at the same time (same results, less waiting).
python run_experiments.py --suite baseline                 # centralized reference score
python run_experiments.py --suite clean                    # every strategy, no attackers
python run_experiments.py --suite sanity                   # does each attack hurt plain averaging?
python run_experiments.py --suite main --seeds 42 43 44    # baselines and our defences, all attacks, 10/30/50% attackers
python run_experiments.py --suite ablation --seeds 42 43 44
python run_experiments.py --suite sensitivity              # one setting changed at a time: alpha, defence settings, attack strength, BatchNorm / gradient clipping

# Summary table (accuracy, precision, recall, F1, detection rates) and plots for the current dataset
python -m src.pipelines.evaluation_pipeline
```

Results are written to `artifacts/<dataset>/results/`: per-round scores, a per-class metrics table, reputation scores and, for our defences and HRA, which clients were flagged.

## Project layout

```
src/configs/        config.yaml, dataset selection, paths
src/components/     data, model, client (training + attacks), server (strategies), evaluation
src/pipelines/      data, centralized baseline, federated training, evaluation (summary table and plots)
run_experiments.py  the experiment runner
notebooks/          dataset overview, client split, results
tests/              164 tests
docs/               living docs at the top, research/ and archive/ below
artifacts/          raw downloads, one folder per dataset, old results
```

More detail: [docs/context.md](docs/context.md). Working rules and known issues: [CLAUDE.md](CLAUDE.md).

## Out of scope

Blockchain, homomorphic encryption, heavy models on clients (CNNs, transformers, LLMs), defence code on clients, and any server-side data for scoring clients.
