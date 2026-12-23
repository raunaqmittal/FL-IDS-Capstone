"""Combine the flat-cosine score (robust) with the flip-pair score: does one score cover all the attacks?"""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, ".")
from analyse import auc, mad_z, s_robust
from src.components.server.aggregator import update_ema, temperature_scaled_softmax, cap_keeping_ratios
from src.components.server.perclass_aggregator import flip_pair_scores
S = sys.argv[1]

z_rob = lambda r: mad_z(s_robust(r))
z_fp = lambda r: flip_pair_scores(r["dW"], r["gW"])
SCORES = {"robust": z_rob, "flippair": z_fp,
          "min(robust, flippair)": lambda r: np.minimum(z_rob(r), z_fp(r)),
          "min, both capped at 0": lambda r: np.minimum(np.minimum(z_rob(r), 0), np.minimum(z_fp(r), 0)),
          "mean of the two": lambda r: (z_rob(r) + z_fp(r)) / 2,
          # tried after the three-seed runs, to close the gap to flippair on label flip: none wins on every attack
          "robust only below -1": lambda r: np.minimum(z_fp(r), np.where(z_rob(r) < -1, z_rob(r), 0.0)),
          "robust only below -3": lambda r: np.minimum(z_fp(r), np.where(z_rob(r) < -3, z_rob(r), 0.0)),
          "min(robust + 1, flippair)": lambda r: np.minimum(z_rob(r) + 1, z_fp(r)),
          "sum of the negatives": lambda r: np.minimum(z_rob(r), 0) + np.minimum(z_fp(r), 0)}

def run(R, fn):
    rep, share, aucs, fa, fh, na, nh = {}, [], [], 0, 0, 0, 0
    for r in R:
        z = fn(r); m = r["mal"] == 1
        w = cap_keeping_ratios(temperature_scaled_softmax(update_ema(rep, [str(i) for i in r["ids"]], z, 0.9, 0.0, -3.0), 2.0), 1 / 14)
        if r["round"] >= 11:
            if m.any(): share.append(w[m].sum()); aucs.append(auc(z, r["mal"]))
            fa += (z[m] < -3).sum(); na += m.sum(); fh += (z[~m] < -3).sum(); nh += (~m).sum()
    return (np.mean(share) if share else np.nan, np.nanmean(aucs) if aucs else np.nan, fa / max(na, 1), fh / nh)

for d in ["nf_ton_iot_v2", "ciciot2023"]:
    print(f"\n=== {d} ===  (attackers are 0.31 of the clients; weight share simulated with the ratio-keeping cap)")
    print(f"{'score':26s} | " + " | ".join(f"{a:>26s}" for a in ["label flip", "sign flip", "min-max"]) + " | clean")
    print(f"{'':26s} | " + " | ".join(["share   AUC  att-fl hon-fl"] * 3) + " | hon-fl")
    data = {a: np.load(f"{S}/{d}_{f}.npz") for a, f in [("flip", "flip"), ("sign", "sign_flip"), ("mm", "min_max"), ("clean", "clean")]}
    R = {a: [{k: z[k][i] for k in z.files} for i in range(50)] for a, z in data.items()}
    for name, fn in SCORES.items():
        cells = []
        for a in ("flip", "sign", "mm"):
            s = run(R[a], fn); cells.append(f"{s[0]:.3f} {s[1]:.3f} {s[2]:6.1%} {s[3]:5.1%}")
        print(f"{name:26s} | " + " | ".join(cells) + f" | {run(R['clean'], fn)[3]:5.1%}")
