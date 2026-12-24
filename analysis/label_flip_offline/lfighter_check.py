"""
Why does LFighter not defend against label flip here? Replays its three steps on the recorded
final-layer updates (seed 42, recorded under `robust`, so they are already clipped to the median norm).
Usage: python analysis/label_flip_offline/lfighter_check.py <folder with the .npz recordings>
"""
import sys
from collections import Counter
import numpy as np
from sklearn.cluster import KMeans
sys.path.insert(0, ".")
from src.components.server.baselines import cluster_dissimilarity

S = sys.argv[1]
SOURCE, BENIGN = 2, 0          # ddos relabelled as benign; the same class indices in both datasets


def lfighter(dW, db, pair=None):
    """Return (the class pair used, k-means labels, the label of the group LFighter keeps)."""
    if pair is None:
        change = np.linalg.norm(dW, axis=-1).sum(axis=0) + np.abs(db).sum(axis=0)
        pair = np.argsort(change)[-2:]
    data = dW[:, pair].reshape(len(dW), -1).astype(np.float64)
    labels = KMeans(n_clusters=2, random_state=0, n_init=10).fit(data).labels_
    scores = [cluster_dissimilarity(data[labels == c], len(data)) for c in (0, 1)]
    return set(int(p) for p in pair), labels, 1 if scores[0] < scores[1] else 0


def report(name, rounds, pair=None):
    pairs, right_pair, clean_split, kept_right = Counter(), 0, 0, 0
    att_dropped = att_total = hon_dropped = hon_total = dropped_size = 0
    for r in rounds:
        mal = r["mal"] == 1
        used, labels, good = lfighter(r["dW"], r["db"], pair)
        pairs[tuple(sorted(used))] += 1
        right_pair += used == {SOURCE, BENIGN}
        dropped = labels != good
        att_dropped += (dropped & mal).sum(); att_total += mal.sum()
        hon_dropped += (dropped & ~mal).sum(); hon_total += (~mal).sum()
        dropped_size += dropped.sum()
        if mal.any():
            # Did k-means put attackers and honest clients in different groups (at most 1 client on the wrong side)?
            wrong = min((labels[mal] == 0).sum() + (labels[~mal] == 1).sum(), (labels[mal] == 1).sum() + (labels[~mal] == 0).sum())
            clean_split += wrong <= 1
            kept_right += labels[~mal].tolist().count(good) > (~mal).sum() / 2      # most honest clients kept
    n = len(rounds)
    print(f"  {name}")
    print(f"    class pair = (benign, ddos) in {right_pair}/{n} rounds; most used pairs: {pairs.most_common(3)}")
    if att_total:
        print(f"    k-means separates attackers from honest (<=1 mistake) in {clean_split}/{n} rounds")
        print(f"    most honest clients are in the kept group in {kept_right}/{n} rounds")
        print(f"    attackers dropped: {att_dropped}/{att_total} = {att_dropped / att_total:.0%}")
    print(f"    honest dropped:    {hon_dropped}/{hon_total} = {hon_dropped / hon_total:.0%};  clients dropped per round: {dropped_size / n:.1f} of 20")


for dataset in ["nf_ton_iot_v2", "ciciot2023"]:
    print(dataset)
    for kind in ["flip", "clean"]:
        z = np.load(f"{S}/{dataset}_{kind}.npz")
        rounds = [{k: z[k][i] for k in z.files} for i in range(len(z["round"])) if z["round"][i] >= 11]
        report(f"{kind}, rounds 11-50, LFighter as published", rounds)
        if kind == "flip":
            report("flip, rounds 11-50, given the true class pair", rounds, pair=np.array([BENIGN, SOURCE]))
