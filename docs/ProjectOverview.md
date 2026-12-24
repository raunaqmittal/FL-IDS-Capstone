# Project overview

> Last updated: 2026-12-21

## What we are building
A Federated Learning intrusion detection system for IoT networks that stays accurate when some participants are malicious.

- **Domain:** network intrusion detection on IoT traffic.
- **Setup:** 50 simulated IoT gateways. Each keeps its traffic data and trains a small MLP locally. A central server combines the models.
- **Data:** NF-ToN-IoT-v2 (main) and CICIoT2023 (second, from real devices). Data is split non-IID across gateways to mimic real networks.
- **Threat:** compromised gateways (Byzantine clients) that send poisoned updates: label flipping, sign flipping, backdoors, and crafted updates such as LIE and Min-Max.
- **Tools:** PyTorch for the model, Flower for federated learning, NumPy and SciPy for the server-side maths.

## The four problems we address

| Problem | Our answer |
|---|---|
| **Honest clients look malicious.** With non-IID data, honest gateways send different-looking updates, and whole-model comparisons flag them. | Compare each client's **update** (its weights minus the global model), with cosine similarity and a robust MAD score. |
| **Label flipping is hidden.** A flipper changes only two class rows of the final layer, so a score over the whole layer misses it. | Read the final layer **one class row at a time** (the flip-pair score). |
| **One client can dominate.** A confident-looking attacker can take most of the weight in the average. | A **cap** limits each client to at most 1/(K - f) of the total; what it cuts off is shared among the others in proportion to their weight. |
| **Hard accept/reject is brittle.** One odd round gets an honest client banned. | A **reputation** per client (exponential moving average) turned into soft weights. |

The defence is called **DuoTrust** (key `combined_full`): it keeps for each client the lower of the whole-update cosine score and the flip-pair score. The other strategies are ablations (one score only, or the cosine on the final layer only: `full_model_cosine`, `flippair`, `robust`, `combined`) and earlier versions. The earlier versions change only how clients are scored: per class row of the final layer (`perclass`, `perclass_ae`), with an SVD penalty for suspicious clients (**MSFT**), with an autoencoder (`ae`), or with an SVD filter (`ssfg`). How each step works: [approach_pipeline_analysis.md](approach_pipeline_analysis.md).

## What is and is not new
Each building block already exists in published work: final-layer scoring (LFighter), MAD with reputation (LASA, HRA and others), capped-simplex weights (FedLAW). We do not claim them as inventions.

Our contribution is the combination, running with **no data on the server**, aimed at two problems of IoT intrusion detection: label flipping hidden by class imbalance, and honest non-IID clients being wrongly flagged. What is ours: the flip-pair score, the pairing of it with a whole-update score (DuoTrust), and the weight cap that keeps ratios. Results are in `CLAUDE.md`, known issues 3, 15 and 19.

## Rules we keep
- All defence logic runs on the server and sees only model weights.
- Clients run only the MLP, because gateways are low-power devices.
- No blockchain, no homomorphic encryption, no server-side validation data.
- Every number we report comes from a saved result file, on leak-free data, with several random seeds.

## Where the project stands
- Done: code, attacks, defences (including per-class and autoencoder scoring), baselines, leak-free data pipeline, two datasets built, centralized reference scores (macro F1 0.722 and 0.686), one experiment runner with seeds and detection logging.
- Not done: the attack sanity check, the full experiments with several seeds, and the investigation of why per-class scoring detects few label flippers.
- Old results (CIC-IDS2017 and CSE-CIC-IDS2018) are kept in `artifacts/ids2018_old_results/` as a record only.
