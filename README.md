# FL-IDS: Byzantine-Robust Federated Intrusion Detection for IoT

A final-year capstone and research project. 50 simulated IoT gateways train a small intrusion-detection model together with Federated Learning. Some gateways are malicious, and the server must limit the damage they do, using only the model weights it receives.

> **Status (2026-12-21):** the code and both datasets are ready, and the data is leak-free. **No final results exist yet.** Everything measured before December 2026 used a dataset with duplicate rows shared between training and test data, and is kept only as a record in `artifacts/ids2018_old_results/`.

## How it works

- **Clients:** 50 gateways, 20 sampled per round, 30 rounds. Each trains an MLP (256, 128, 64, LayerNorm) on its own traffic for 3 local epochs. Data is split non-IID with a Dirichlet distribution (alpha 0.5).
- **Server:** receives weights only. It holds no data for scoring clients.
- **Attackers:** 10% to 50% of clients. Attacks: label flip, sign flip, backdoor, LIE, Min-Max, Min-Sum, and trust-then-strike.
- **Main metric:** macro F1, because the classes are imbalanced.

### The defence (AL-CMT), run every round on the server
1. Clip each client update to the median size of the round.
2. Take only the final classification layer and compare clients with cosine similarity.
3. Turn each client's similarity into a robust score (MAD z-score).
4. Update a long-term reputation per client (exponential moving average).
5. Turn reputations into weights (softmax), and cap any single client's weight (capped simplex).
6. Average the full models with those weights.

**MSFT** (strategy key `triage`) adds one step after step 3: clients with a low score get an extra penalty based on an SVD of their final-layer vectors.

Details, known weaknesses and planned changes: [docs/approach_pipeline_analysis.md](docs/approach_pipeline_analysis.md).

## Datasets

| Name | Role | Train / val / test rows | Features | Classes |
|---|---|---|---|---|
| `nf_ton_iot_v2` | Main | 657,881 / 91,253 / 182,275 | 34 | 10 |
| `ciciot2023` | Second: traffic from real IoT devices | 866,524 / 123,714 / 247,420 | 37 | 8 attack families |
| `ton_iot` | Small fallback version | 130,448 / 18,204 / 36,380 | 91 | 10 |

The data pipeline removes duplicate rows, splits 70/10/20, and only then fits the scaler and feature filters, on training rows only. No row appears in two splits.

Choose a dataset with `data.dataset` in [src/configs/config.yaml](src/configs/config.yaml), or for one run with the `FL_DATASET` environment variable.

## Strategies

| Key | What it is |
|---|---|
| `fedavg` | Plain averaging, weighted by client data size |
| `fedavg_uniform` | Plain averaging with equal weights. The fair no-defence comparison for our methods |
| `trimmed_mean`, `krum`, `geomed`, `layerwise_cosine_krum` | Classical robust baselines |
| `hra` | Hybrid Reputation Aggregation, a recent competitor |
| `robust` | AL-CMT (ours) |
| `triage` | MSFT (ours): AL-CMT plus the SVD penalty |
| `ssfg` | Ours: AL-CMT with an SVD filter on all clients |
| `full_model_cosine`, `final_no_simplex` | Ablations of AL-CMT |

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

# Centralized baseline for the current dataset (a reference score, not used by FL)
python -m src.pipelines.centralized_training_pipeline

# One federated experiment
python -c "from src.pipelines.training_pipeline import run_experiment; run_experiment(results_suffix='_my_run', strategy_name='robust')"

# A suite of experiments: clean, label_flip, backdoor, min_max, lie, mimicry, ablation, all
python run_all_experiments.py --exp clean
```

Results are written to `artifacts/<dataset>/results/`. Result CSVs are appended to, so use a new `results_suffix` for each run.

## Project layout

```
src/configs/        config.yaml, dataset selection, paths
src/components/     data, model, client (training + attacks), server (strategies), evaluation
src/pipelines/      data, centralized baseline, federated training
tests/              114 tests
docs/               living docs at the top, research/ and archive/ below
artifacts/          raw downloads, one folder per dataset, old results
```

More detail: [docs/context.md](docs/context.md). Working rules and known issues: [CLAUDE.md](CLAUDE.md).

## Out of scope

Blockchain, homomorphic encryption, heavy models on clients (CNNs, transformers, LLMs), defence code on clients, and any server-side data for scoring clients.
