"""
Would a harder penalty on low-scoring clients help DuoTrust? Replays the recorded rounds (seed 42,
`dump_pair.py` recordings) with DuoTrust's score and different ways of turning it into weights.
Usage: python analysis/label_flip_offline/harder.py <folder with the .npz recordings>
"""
import sys
import numpy as np
sys.path.insert(0, ".")
from src.components.server.aggregator import (compute_mad_scores as mad, update_ema,
                                              temperature_scaled_softmax, cap_keeping_ratios)
from src.components.server.perclass_aggregator import flip_pair_scores
S = sys.argv[1]
CAP = 1 / 14


def weights(r, rep, fp_scale=1.0, floor=-3.0, temp=2.0, cap=True, drop_rep=None, drop_now=None):
    """DuoTrust's weights for one round. The keyword arguments are the changes being tried."""
    z = np.minimum(mad(r["sim_full"]), fp_scale * flip_pair_scores(r["dW"], r["gW"]))
    reputation = update_ema(rep, [str(i) for i in r["ids"]], z, 0.9, 0.0, floor)
    w = temperature_scaled_softmax(reputation, temp)
    if drop_rep is not None:
        w = np.where(reputation < drop_rep, 0.0, w)       # drop clients with a bad reputation
    if drop_now is not None:
        w = np.where(z < drop_now, 0.0, w)                # drop clients with a bad score this round
    w = w / w.sum()
    return cap_keeping_ratios(w, CAP) if cap else w


VARIANTS = {
    "DuoTrust as it is":                {},
    "temperature 5":                    {"temp": 5.0},
    "EMA floor -6":                     {"floor": -6.0},
    "EMA floor -6, temperature 5":      {"floor": -6.0, "temp": 5.0},
    "no cap":                           {"cap": False},
    "flip-pair score x2":               {"fp_scale": 2.0},
    "flip-pair score x2, floor -6":     {"fp_scale": 2.0, "floor": -6.0},
    "drop if reputation < -0.5":        {"drop_rep": -0.5},
    "drop if reputation < -1.0":        {"drop_rep": -1.0},
    "drop if this round's score < -3":  {"drop_now": -3.0},
}


def run(rounds, options):
    """Mean attacker weight share, and share of honest clients left with almost no weight (< 1%)."""
    rep, share, honest_out, honest_n = {}, [], 0, 0
    for r in rounds:
        w = weights(r, rep, **options)
        mal = r["mal"] == 1
        if r["round"] >= 11:
            if mal.any():
                share.append(w[mal].sum())
            honest_out += (w[~mal] < 0.01).sum(); honest_n += (~mal).sum()
    return (np.mean(share) if share else np.nan), honest_out / honest_n


for d in ["nf_ton_iot_v2", "ciciot2023"]:
    print(f"\n=== {d} ===  attackers are 0.31 of the clients. share = attackers' weight share; out = honest clients with weight < 1%")
    print(f"{'weights':32s} | {'label flip':>13s} | {'sign flip':>13s} | {'min-max':>13s} | clean")
    print(f"{'':32s} | " + " | ".join(["share    out"] * 3) + "  |   out")
    data = {a: np.load(f"{S}/{d}_{a}_pair.npz") for a in ("flip", "sign_flip", "min_max", "clean")}
    R = {a: [{k: z[k][i] for k in z.files} for i in range(50)] for a, z in data.items()}
    for name, options in VARIANTS.items():
        cells = [run(R[a], options) for a in ("flip", "sign_flip", "min_max")]
        print(f"{name:32s} | " + " | ".join(f"{s:.3f} {o:6.1%}" for s, o in cells) + f"  | {run(R['clean'], options)[1]:5.1%}")
