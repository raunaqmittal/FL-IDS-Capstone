# Offline tests of label-flip scores (2026-12-22)

Why this folder exists: these scripts produced the numbers behind `flippair` and behind the
rejection of two published ideas. They are evidence for the paper, not part of the pipeline.

**Setup.** One 50-round run of `robust` per dataset was recorded twice: with 30% label flippers
(ddos relabelled as benign from round 11) and with no attackers, seed 42. Each round's clipped
final-layer updates, the global final layer and the attacker flags were saved. Every candidate
score was then computed on these recordings. `results_seed42.txt` is the full output.

| Script | What it tests |
|---|---|
| `dump.py` | Records the updates (run it to rebuild the recordings; they are not kept in git, about 2 MB each) |
| `analyse.py` | Current scores, the report's triple product, its three factors, LFighter-style row picking, bias signals (true class pair given where marked) |
| `analyse2.py` - `analyse6.py` | Ways to find the flipped pair without being told: per-entry z-scores, group rules, owned rows, cohort anchors |
| `look.py` | Raw view of one attack round: how attackers' and honest clients' rows move |
| `analyse7.py`, `analyse8.py` | The "tight group against the majority" mark, and its product with the "pulled toward the class" mark (`gap*pullcen` is what became `flip_pair_scores()`) |
| `combined.py` | The lower of the `robust` and flip-pair scores on recordings of label flip, sign flip, Min-Max and a clean run (what became `combined`), and four other ways to combine them: each one that helps label flip loses the same on sign flip |
| `dump_full.py`, `full_layers.py` | Why `full_model_cosine` finds label flippers: records every layer's update (about 190 MB per dataset), then scores each layer alone. The hidden layers separate attackers, the final layer does not |
| `dump_pair.py`, `pairing.py` | The flip-pair score paired with the whole-model cosine instead of the final-layer cosine, on label flip, sign flip, Min-Max and a clean run: attackers' weight share under label flip drops a little further (0.187 to 0.174, 0.178 to 0.150), sign flip and Min-Max change by 0.015 or less |
| `lfighter_check.py` | Why the LFighter baseline does not defend: replays its three steps on the `dump.py` recordings. Its pair selection picks the flipped pair in 0 of 40 rounds; given the true pair its k-means drops 94% / 100% of attackers |
| `harder.py` | DuoTrust's score with nine harder ways of turning it into weights (higher temperature, lower EMA floor, no cap, dropping clients). Only removing the cap cuts the attackers' share much (label flip 0.174 to 0.116, 0.150 to 0.087), and it leaves 17% / 14% of honest clients with almost no weight in a clean run against 7% / 6% |
| `sim.py`, `sim3.py`, `sim4.py`, `capfn.py` | Each score fed through the real EMA, softmax and cap: attacker weight share, and the capped simplex against a cap that keeps ratios |

Run one with: `python analysis/label_flip_offline/analyse.py <folder with the recordings>`

AUC here means: the chance that a random attacker scores lower than a random honest client in
the same round, averaged over rounds 11-50. 0.5 is no better than guessing.

**Main findings** (all in `results_seed42.txt`, `nf_ton_iot_v2` / `ciciot2023`):
- `robust` AUC 0.530 / 0.547; `perclass` 0.587 / 0.772.
- The research report's triple product: 0.532 / 0.499 even with the true pair given. Of its three
  factors only "target row moves toward the source class's global row" works (0.998 / 1.000);
  "source row moves away from its own global row" gives 0.522 / 0.368.
- Picking the two rows with the largest update (LFighter) never picked the flipped pair.
- The flip-pair score, with no knowledge of the pair: 0.905 / 0.962.
- One seed and one attack: the scores were designed on these recordings, so they are not a test
  of `flippair`. The real runs are in `artifacts/<dataset>/results/`.
