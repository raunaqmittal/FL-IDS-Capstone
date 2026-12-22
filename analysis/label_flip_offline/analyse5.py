"""Gate rows by ownership: a row counts for a client only when it moves toward its OWN class direction."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from analyse import auc, mad_z
from analyse2 import transfer
S = sys.argv[1]
np.set_printoptions(precision=2, suppress=True, linewidth=200)

def gated(r, centre, gate=0.0):
    A = transfer(r); K, C, _ = A.shape
    own = A[:, np.arange(C), np.arange(C)] > gate            # K x C: client seems to hold class t
    X = A.copy()
    X[:, np.arange(C), np.arange(C)] = np.nan
    X[~own] = np.nan                                         # drop whole rows the client does not own
    if centre:
        X = X - np.nanmedian(X, axis=0)
    X = np.where(np.isnan(X), -np.inf, X)
    return X.reshape(K, -1)

def g_raw(r):  return -gated(r, False).max(axis=1)
def g_cen(r):  return -gated(r, True).max(axis=1)
def g_raw_nogate(r): return -gated(r, False, gate=-2).max(axis=1)
def g_cen_nogate(r): return -gated(r, True, gate=-2).max(axis=1)

V = {"max toward-other cosine, owned rows": g_raw, "same, minus cohort median": g_cen,
     "max toward-other cosine, all rows": g_raw_nogate, "same, minus cohort median (all rows)": g_cen_nogate}

for d in ["nf_ton_iot_v2", "ciciot2023"]:
    zf, zc = np.load(f"{S}/{d}_flip.npz"), np.load(f"{S}/{d}_clean.npz")
    F = [{k: zf[k][i] for k in zf.files} for i in range(50)]
    Cn = [{k: zc[k][i] for k in zc.files} for i in range(50)]
    print(f"\n=== {d} ===")
    A = np.concatenate([transfer(r) for r in Cn[10:]])
    print("clean run, median transfer matrix (row t update vs class s direction):\n", np.median(A, axis=0))
    print("clean run, 95th percentile:\n", np.quantile(A, 0.95, axis=0))
    r = F[20]; A = transfer(r); C = A.shape[1]
    own = A[:, np.arange(C), np.arange(C)]
    print("round 21 attackers: own-row alignment of benign row", np.round(own[r['mal']==1, 0], 2), "of ddos row", np.round(own[r['mal']==1, 2], 2))
    print(f"{'score':40s} AUC  | flip: raw score attackers (median)  honest (median, min) | z<-3 att  hon | clean z<-3")
    for name, fn in V.items():
        aucs, a, h, fa, fh, fc = [], [], [], [], [], []
        for r in F[10:]:
            s = fn(r); m = r["mal"]; aucs.append(auc(s, m)); a.extend(s[m == 1]); h.extend(s[m == 0])
            z = mad_z(s); fa.extend(z[m == 1] < -3); fh.extend(z[m == 0] < -3)
        for r in Cn:
            fc.extend(mad_z(fn(r)) < -3)
        print(f"{name:40s} {np.nanmean(aucs):.3f} | {np.median(a):+.2f}   {np.median(h):+.2f} {np.min(h):+.2f} | {np.mean(fa):6.1%} {np.mean(fh):5.1%} | {np.mean(fc):5.1%}")
