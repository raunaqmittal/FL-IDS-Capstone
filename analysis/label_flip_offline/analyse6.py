"""Anchor on the cohort instead of the global model: does client k's row t move the way the COHORT moves row s?"""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from analyse import auc, mad_z, unit
S = sys.argv[1]
np.set_printoptions(precision=2, suppress=True, linewidth=200)

def cross(r, anchor="median"):
    """P[k, t, s] = cosine between client k's update of row t and the cohort's typical update of row s."""
    U = unit(r["dW"].astype(np.float64))                    # K x C x D, each row unit length
    M = np.median(U, axis=0) if anchor == "median" else U.mean(axis=0)
    return np.einsum("ktd,sd->kts", U, unit(M))

def off(P):
    return P[:, ~np.eye(P.shape[1], dtype=bool)]

def c_true(r):      return -cross(r)[:, 0, 2]
def c_max(r):       return -off(cross(r)).max(axis=1)
def c_max_cen(r):
    X = off(cross(r)); return -(X - np.median(X, axis=0)).max(axis=1)
def c_diag_min(r):                                           # own row against the cohort's same row = perclass idea
    P = cross(r); C = P.shape[1]; return P[:, np.arange(C), np.arange(C)].min(axis=1)
def c_swap(r):
    """Largest 'swap': my row t looks like the cohort's row s, and my row s goes against the cohort's row s."""
    P = cross(r); C = P.shape[1]
    d = P[:, np.arange(C), np.arange(C)]                     # K x s
    sw = np.maximum(P, 0) * np.maximum(-d, 0)[:, None, :]    # [k, t, s]
    return -off(sw).max(axis=1)
def c_swap_true(r):
    P = cross(r); return -(max0(P[:, 0, 2]) * max0(-P[:, 2, 2]))
def max0(x): return np.maximum(x, 0)
def c_diff(r):
    """max over pairs of P[t,s] - P[s,s]: my row t follows the cohort's row s more than my own row s does."""
    P = cross(r); C = P.shape[1]
    d = P[:, np.arange(C), np.arange(C)]
    return -off(P - d[:, None, :]).max(axis=1)

V = {"true pair: benign row vs cohort ddos row": c_true, "blind: max over pairs": c_max, "blind: max over pairs, centred": c_max_cen,
     "blind: min own row vs cohort same row": c_diag_min, "true pair swap product": c_swap_true, "blind: max swap product": c_swap,
     "blind: max (P[t,s] - P[s,s])": c_diff}

for d in ["nf_ton_iot_v2", "ciciot2023"]:
    zf, zc = np.load(f"{S}/{d}_flip.npz"), np.load(f"{S}/{d}_clean.npz")
    F = [{k: zf[k][i] for k in zf.files} for i in range(50)]
    Cn = [{k: zc[k][i] for k in zc.files} for i in range(50)]
    print(f"\n=== {d} ===")
    P = np.concatenate([cross(r) for r in Cn[10:]])
    print("clean run 95th percentile of P (row t vs cohort row s):\n", np.quantile(P, 0.95, axis=0))
    r = F[20]; P = cross(r)
    print("round 21 true entry: attackers", np.round(np.sort(P[r['mal']==1, 0, 2]), 2), "honest", np.round(np.sort(P[r['mal']==0, 0, 2]), 2))
    print(f"{'score':42s} AUC  | raw: attackers median, honest median / min | z<-3 att  hon | clean z<-3 | clean raw min, 1st pct")
    for name, fn in V.items():
        aucs, a, h, fa, fh, fc, craw = [], [], [], [], [], [], []
        for r in F[10:]:
            s = fn(r); m = r["mal"]; aucs.append(auc(s, m)); a.extend(s[m == 1]); h.extend(s[m == 0])
            z = mad_z(s); fa.extend(z[m == 1] < -3); fh.extend(z[m == 0] < -3)
        for r in Cn:
            s = fn(r); fc.extend(mad_z(s) < -3); craw.extend(s)
        print(f"{name:42s} {np.nanmean(aucs):.3f} | {np.median(a):+.2f}  {np.median(h):+.2f} / {np.min(h):+.2f} | {np.mean(fa):6.1%} {np.mean(fh):5.1%} | {np.mean(fc):5.1%} | {np.min(craw):+.2f} {np.quantile(craw, 0.01):+.2f}")
