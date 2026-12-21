# Project overview

> Last updated: 2026-12-21

## What we are building
A Federated Learning intrusion detection system for IoT networks that stays accurate when some participants are malicious.

- **Domain:** network intrusion detection on IoT traffic.
- **Setup:** 50 simulated IoT gateways. Each keeps its traffic data and trains a small MLP locally. A central server combines the models.
- **Data:** NF-ToN-IoT-v2 (main) and CICIoT2023 (second, from real devices). Data is split non-IID across gateways to mimic real networks.
- **Threat:** compromised gateways (Byzantine clients) that send poisoned updates: label flipping, sign flipping, backdoors, and crafted updates such as LIE and Min-Max.
- **Tools:** PyTorch for the model, Flower for federated learning, NumPy and SciPy for the server-side maths.

## The three problems we address

| Problem | Our answer |
|---|---|
| **Honest clients look malicious.** With non-IID data, honest gateways send different-looking updates, and whole-model comparisons flag them. | Compare only the **final classification layer**, with cosine similarity and a robust MAD score. |
| **One client can dominate.** A confident-looking attacker can take most of the weight in the average. | A **capped simplex** limits each client to at most 1/(K - f) of the total. |
| **Hard accept/reject is brittle.** One odd round gets an honest client banned. | A **reputation** per client (exponential moving average) turned into soft weights. |

The combined method is called **AL-CMT**. **MSFT** extends it with an SVD-based penalty for suspicious clients. How each step works: [approach_pipeline_analysis.md](approach_pipeline_analysis.md).

## What is and is not new
Each building block already exists in published work: final-layer scoring (LFighter), MAD with reputation (LASA, HRA and others), capped-simplex weights (FedLAW). We do not claim them as inventions.

Our contribution is the combination, running with **no data on the server**, aimed at two problems of IoT intrusion detection: label flipping hidden by class imbalance, and honest non-IID clients being wrongly flagged.

## Rules we keep
- All defence logic runs on the server and sees only model weights.
- Clients run only the MLP, because gateways are low-power devices.
- No blockchain, no homomorphic encryption, no server-side validation data.
- Every number we report comes from a saved result file, on leak-free data, with several random seeds.

## Where the project stands
- Done: code, attacks, defences, baselines, leak-free data pipeline, two datasets built.
- Not done: baselines on the new datasets, the planned defence upgrades, and the full experiments.
- Old results (CIC-IDS2017 and CSE-CIC-IDS2018) are kept in `artifacts/ids2018_old_results/` as a record only.
