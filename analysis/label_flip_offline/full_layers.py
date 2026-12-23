"""Which layers let the whole-model cosine score find label flippers? Uses recordings of every layer's update."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, ".")
from analyse import auc
from src.components.server.aggregator import (compute_layer_wise_cosine_similarity as cos, compute_mad_scores as mad,
                                              update_ema, temperature_scaled_softmax, cap_keeping_ratios)
S = sys.argv[1]

def study(z, pick):
    """AUC, simulated attacker weight share, flag rates and mean cosines for the score built from layers `pick`."""
    rep, aucs, share, fa, fh, na, nh, hh, aa, ha = {}, [], [], 0, 0, 0, 0, [], [], []
    for i in range(len(z["round"])):
        v = np.concatenate([z[f"L{k}"][i] for k in pick], axis=1)
        sim = cos(v); s = mad(sim); m = z["mal"][i] == 1
        w = cap_keeping_ratios(temperature_scaled_softmax(update_ema(rep, [str(c) for c in z["ids"][i]], s, 0.9, 0.0, -3.0), 2.0), 1 / 14)
        if z["round"][i] >= 11 and m.any():
            aucs.append(auc(s, z["mal"][i])); share.append(w[m].sum())
            fa += (s[m] < -3).sum(); na += m.sum(); fh += (s[~m] < -3).sum(); nh += (~m).sum()
            off = ~np.eye(len(m), dtype=bool)
            hh.append(sim[np.ix_(~m, ~m)][off[np.ix_(~m, ~m)]].mean()); ha.append(sim[np.ix_(~m, m)].mean())
            if m.sum() > 1: aa.append(sim[np.ix_(m, m)][off[np.ix_(m, m)]].mean())
    return np.nanmean(aucs), np.mean(share), fa / na, fh / nh, np.mean(hh), np.mean(aa), np.mean(ha)

for d in ["nf_ton_iot_v2", "ciciot2023"]:
    z = dict(np.load(f"{S}/{d}_flip_full.npz"))
    layers = sorted(int(k[1:]) for k in z if k[0] == "L")
    sq = np.array([[(z[f"L{k}"][i].astype(np.float64) ** 2).sum(axis=1).mean() for k in layers] for i in range(10, 50)]).mean(axis=0)
    print(f"\n=== {d} ===  label flip, 30% attackers, rounds 11-50 (attackers are 0.31 of the clients)")
    print(f"{'layers used for the cosine':34s} size  norm-share |  AUC  att-share att-fl hon-fl | cos hon-hon att-att hon-att")
    groups = [("whole model (full_model_cosine)", layers), ("final layer weights (robust)", layers[-2:-1]),
              ("whole model without final layer", layers[:-2])]
    groups += [(f"only L{k}", [k]) for k in layers]
    for name, pick in groups:
        r = study(z, pick)
        size = sum(z[f"L{k}"].shape[2] for k in pick)
        print(f"{name:34s} {size:5d}  {sq[pick].sum() / sq.sum():9.3f} | {r[0]:.3f}  {r[1]:.3f}  {r[2]:6.1%} {r[3]:5.1%} |    {r[4]:6.3f}  {r[5]:6.3f}  {r[6]:6.3f}")
