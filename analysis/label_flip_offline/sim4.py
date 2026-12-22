import sys
import numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, ".")
from sim3 import proportional_cap
from src.components.server.aggregator import update_ema, temperature_scaled_softmax, project_capped_simplex
from src.components.server.perclass_aggregator import flip_pair_scores
S = sys.argv[1]
def run(R, thr, wf):
    rep, share, fa, fh, na, nh = {}, [], 0, 0, 0, 0
    for r in R:
        z = flip_pair_scores(r["dW"], r["gW"]); m = r["mal"] == 1
        w = wf(temperature_scaled_softmax(update_ema(rep, [str(i) for i in r["ids"]], z, 0.9, 0.0, thr), 2.0))
        if r["round"] >= 11: share.append(w[m].sum())
        fa += (z[m] < thr).sum(); na += m.sum(); fh += (z[~m] < thr).sum(); nh += (~m).sum()
    return np.mean(share) if share else 0, fa / max(na, 1), fh / nh
for d in ["nf_ton_iot_v2", "ciciot2023"]:
    zf, zc = np.load(f"{S}/{d}_flip.npz"), np.load(f"{S}/{d}_clean.npz")
    F = [{k: zf[k][i] for k in zf.files} for i in range(50)]; Cn = [{k: zc[k][i] for k in zc.files} for i in range(50)]
    print(d, " threshold | weights | attacker share, attackers flagged, honest flagged | clean flagged")
    for thr in (-3.0, -4.0, -5.0, -6.0):
        for wn, wf in [("simplex", lambda v: project_capped_simplex(v, 1/14)), ("propcap", lambda v: proportional_cap(v, 1/14)), ("softmax", lambda v: v)]:
            a = run(F, thr, wf); c = run(Cn, thr, wf)
            print(f"   {thr:5.1f} {wn:8s} {a[0]:.3f} {a[1]:6.1%} {a[2]:5.1%} | {c[2]:5.1%}")
