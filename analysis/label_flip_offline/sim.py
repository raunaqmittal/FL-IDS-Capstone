"""Feed each candidate score through the real EMA -> softmax -> capped simplex and report attacker weight share."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, ".")
from analyse import mad_z, s_robust, s_perclass
from analyse8 import comb
from src.components.server.aggregator import update_ema, temperature_scaled_softmax, project_capped_simplex, compute_mad_scores
S = sys.argv[1]

def qn_z(x):
    d = np.abs(x[:, None] - x[None, :])[np.triu_indices(len(x), 1)]
    h = len(x) // 2 + 1; k = h * (h - 1) // 2
    return (x - np.median(x)) / (0.841 * 2.21914 * np.partition(d, k - 1)[k - 1] + 1e-9)

def run(R, fn, zfn=mad_z, mom=0.9, temp=2.0, thr=-3.0, lo=None):
    rep, share, flagA, flagH, nA, nH, minw = {}, [], 0, 0, 0, 0, []
    for r in R:
        z = zfn(fn(r))
        if lo is not None:
            z = np.minimum(z, 0) if lo == "onesided" else z
        ids = [str(i) for i in r["ids"]]
        rp = update_ema(rep, ids, z, mom, 0.0, thr)
        w = project_capped_simplex(temperature_scaled_softmax(rp, temp), 1 / 14)
        m = r["mal"] == 1
        if r["round"] >= 11:
            share.append((w[m].sum(), m.mean()))
            flagA += (z[m] < thr).sum(); nA += m.sum(); flagH += (z[~m] < thr).sum(); nH += (~m).sum()
        minw.append((w < 0.5 / len(w)).mean())
    sh = np.array(share)
    return sh[:, 0].mean(), sh[:, 1].mean(), sh[-20:, 0].mean(), flagA / max(nA, 1), flagH / max(nH, 1), np.mean(minw)

for d in ["nf_ton_iot_v2", "ciciot2023"]:
    zf, zc = np.load(f"{S}/{d}_flip.npz"), np.load(f"{S}/{d}_clean.npz")
    F = [{k: zf[k][i] for k in zf.files} for i in range(50)]
    Cn = [{k: zc[k][i] for k in zc.files} for i in range(50)]
    print(f"\n=== {d} ===   attacker share of sampled clients in attack rounds = {np.mean([ (r['mal']==1).mean() for r in F[10:]]):.3f}")
    print(f"{'score / z':44s} att weight share 11-50, 31-50 | flagged att  hon | clean: flagged, clients under half weight")
    for name, fn, zfn in [("robust (flat cosine), MAD", s_robust, mad_z), ("perclass worst row, MAD", s_perclass, mad_z),
                          ("gap*pullcen, MAD", comb("gap*pullcen"), mad_z), ("gap*pullcen, Qn", comb("gap*pullcen"), qn_z),
                          ("near*pullcen, MAD", comb("near*pullcen"), mad_z), ("gap+pullcen, MAD", comb("gap+pullcen"), mad_z)]:
        a = run(F, fn, zfn); c = run(Cn, fn, zfn)
        print(f"{name:44s} {a[0]:.3f} {a[2]:.3f} | {a[3]:6.1%} {a[4]:5.1%} | {c[4]:5.1%} {c[5]:5.1%}")
    for mom in (0.9, 0.7, 0.5):
        a = run(F, comb("gap*pullcen"), mad_z, mom=mom); c = run(Cn, comb("gap*pullcen"), mad_z, mom=mom)
        print(f"{'gap*pullcen, MAD, EMA momentum ' + str(mom):44s} {a[0]:.3f} {a[2]:.3f} | {a[3]:6.1%} {a[4]:5.1%} | {c[4]:5.1%} {c[5]:5.1%}")
