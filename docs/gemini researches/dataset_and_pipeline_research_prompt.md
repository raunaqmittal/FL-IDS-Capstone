# Research prompt: better dataset, comparable papers and pipeline improvements

Paste everything below the line into Gemini Deep Research. Check the research plan it shows before it starts, and edit the plan if a task is missing.

---

## Role and goal

Act as a research assistant for a final-year capstone that will be written up as a research paper. The topic is **Byzantine-robust federated learning for network intrusion detection in IoT**.

I need three things from you, in this order of importance:

1. **A better dataset** for this project, with published papers that used it in the same setting, so I can compare my numbers against theirs.
2. **Trustworthy papers doing similar work**, with their exact experimental setup and reported results.
3. **Concrete improvements to my defence pipeline**, each backed by a paper.

## My project

- **Setting:** 50 simulated IoT clients, 20 sampled per round, 30 rounds, 3 local epochs, Adam, batch size 512. Built with Flower and PyTorch.
- **Model:** a small MLP (hidden layers 256, 128, 64, LayerNorm) for multi-class traffic classification. Clients run only this MLP, because they are meant to be low-power gateways.
- **Data split:** non-IID across clients with a Dirichlet distribution, alpha 0.5 (also tested 0.1, 0.3, 1.0).
- **Threat model:** 10% to 50% of clients are malicious. Attacks implemented: targeted label flipping (attack class relabelled as benign), sign flipping, backdoor trigger, LIE ("A Little Is Enough"), Min-Max and Min-Sum (Shejwalkar and Houmansadr, NDSS 2021), and a trust-then-strike attack that behaves honestly for several rounds first.
- **Constraints:** all defence logic runs on the server and uses only the clients' model weights. The server holds no data for scoring clients. No blockchain, no homomorphic encryption, no heavy models on clients.

### My defence pipeline (run each round on the server)

1. Clip every client update to the median L2 norm of the round (idea from FLAME, USENIX Security 2022).
2. Take only the **final classification layer** of each client model and compute pairwise cosine similarity.
3. Turn each client's median similarity into a robust z-score using the median absolute deviation (MAD).
4. Update a per-client reputation with an exponential moving average (momentum 0.9), with a floor so one bad round does not ruin a client.
5. Convert reputations to weights with a temperature-scaled softmax.
6. Project the weights onto a **capped simplex**, so no client can hold more than 1/(K - f) of the total, where f is the assumed number of attackers.
7. Aggregate the whole model with these weights.

I call steps 1 to 7 "AL-CMT". My main proposed method, "MSFT", adds one stage after step 3: clients with a low z-score are treated as suspicious, an SVD is run on only their final-layer vectors, and each loses extra score in proportion to its projection on the top singular vector (inspired by DnC, NDSS 2021).

Baselines I implemented: FedAvg, trimmed mean, Krum, geometric median, layer-wise cosine Krum, and Hybrid Reputation Aggregation (HRA).

### Current dataset and why I want to replace it

I use **CSE-CIC-IDS2018** (about 16.2 million flow records, 15 classes). After an audit I found serious problems:

- About 19% of test rows had an exact duplicate in the training data under a random split.
- Removing duplicates leaves 13.4 million rows. Two attack classes (DoS-SlowHTTPTest and FTP-BruteForce) almost disappear, because their flows have identical feature values but different labels.
- Classes are extremely imbalanced: benign is about 90% of rows, and some attack classes have under 200 rows.
- It is enterprise network traffic, not IoT traffic, although my project is about IoT.

### Honest state of my results

Treat these as preliminary. They were measured before I fixed the data leakage and several bugs, so I will re-run everything.

- Clean training, no attackers: macro F1 about 0.65 for FedAvg and 0.68 for AL-CMT. Accuracy is about 98% for both, which hides the weak minority-class performance.
- Label flipping at 30% malicious clients: AL-CMT flagged only about 2% of malicious updates, and the attack barely hurt even plain FedAvg.
- Sign flipping scaled by 5 at 30% malicious clients: FedAvg collapsed to macro F1 0.06, AL-CMT held 0.58 and flagged about 98% of malicious updates.
- No full result exists yet for MSFT.

So my defence works against large, obvious updates but not against stealthy label flipping. I want help on exactly that weakness.

## Task 1: recommend a better dataset

I am considering **CICIoT2023** (Canadian Institute for Cybersecurity). Evaluate it and at least four alternatives, for example Edge-IIoTset, TON_IoT, N-BaIoT, Bot-IoT, IoT-23, CICIoMT2024, CIC IoV2024, UNSW-NB15 and 5G-NIDD. For each dataset give:

- Year, source institution, download location and licence.
- Size, number of features, number of classes and how imbalanced they are.
- Whether it is real IoT device traffic.
- **Known quality problems:** duplicate rows, label errors, conflicting labels, unrealistic traffic, leakage-prone features. Cite papers that documented them.
- Whether an official train/test split exists, and what split papers commonly use.
- **Which papers used it for federated learning under poisoning or Byzantine attacks**, with their model, number of clients, non-IID method, attack types, malicious fraction and reported metrics.

Then recommend **one primary dataset and one secondary dataset** and justify the choice. The deciding factor is how many reputable papers I can compare against directly in the same setting.

## Task 2: find comparable papers

Find papers that study robust aggregation or poisoning defences for federated intrusion detection. For each paper, extract into a table:

- Title, authors, venue, year, DOI or arXiv link, and whether code is public.
- Dataset and preprocessing (duplicate removal, feature selection, split).
- Model, number of clients, clients per round, rounds, and how non-IID data was created.
- Attacks, malicious fraction, and whether attackers collude or adapt to the defence.
- Defences compared.
- Reported numbers: accuracy, macro F1, attack success rate, and detection rate of malicious clients.

Flag which papers have a setup close enough to mine that their numbers are directly comparable, and say what I would need to change to match them.

## Task 3: improvements to my pipeline

Suggest improvements, each tied to a specific paper, for these weaknesses:

1. Detecting **targeted label flipping**, where malicious updates look almost like honest ones in the final layer.
2. Separating **honest non-IID clients from attackers**. My cosine and MAD score flags about 10% of honest clients in clean rounds.
3. Defences that hold when attackers are **half or more** of the sampled clients, or that state their breakdown point clearly.
4. **Adaptive attackers** who know the defence, including trust-building attacks against reputation systems.
5. Fair comparison practice: how papers handle client-size weighting versus uniform weighting, number of random seeds, and which metric to report under class imbalance.

For each suggestion state: the idea, the paper, the expected benefit, the cost on the server, and whether it fits my constraints (server-side only, weights only, no server data).

Also tell me whether combining final-layer cosine scoring, MAD, reputation and capped-simplex weighting has already been published, and by whom. I need to know how novel my method is.

## Source rules

- Prefer peer-reviewed work from 2021 to 2026 in strong venues: IEEE S&P, USENIX Security, NDSS, ACM CCS, NeurIPS, ICML, ICLR, IEEE TIFS, IEEE TDSC, IEEE IoT Journal, Computers & Security, and similar. Include foundational older papers where needed.
- arXiv preprints are acceptable if clearly marked as not peer reviewed.
- Exclude predatory or unknown journals, blog posts, and papers that do not describe their experimental setup.
- Give a working link for every paper. **If you cannot verify that a paper exists, leave it out.**
- Quote numbers exactly as reported and say which table or figure they come from. Where a paper does not report something, write "not reported" instead of estimating.
- Point out weaknesses in the papers too, such as testing only IID data, only one seed, or reporting accuracy alone on imbalanced data.

## Output format

1. A one-page summary with your dataset recommendation and the top five pipeline improvements.
2. Dataset comparison table (Task 1).
3. Paper comparison table (Task 2).
4. Improvement list (Task 3), ordered by expected benefit for the effort.
5. A short "open questions and uncertainty" section listing anything you could not verify.
6. Full reference list with links.
