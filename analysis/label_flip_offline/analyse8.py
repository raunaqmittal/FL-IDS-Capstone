"""Combine two things a flipper must do for the SAME class s: (1) its row s sits in a tight group against the
majority, (2) one of its other rows moves toward class s's direction."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from analyse import auc, mad_z, unit
from analyse2 import transfer
from analyse7 import clique
S = sys.argv[1]

def parts(r):
    A = transfer(r); K, C, _ = A.shape
    Ac = A - np.median(A, axis=0)
    eye = np.eye(C, dtype=bool)
    pull_raw = np.where(eye, -np.inf, A).max(axis=1)            # K x s: strongest pull of another row toward s
    pull_cen = np.where(eye, -np.inf, Ac).max(axis=1)
    return pull_raw, pull_cen

def comb(kind):
    def f(r):
        pr, pc = parts(r)
        p0 = lambda x: np.maximum(x, 0)
        if kind == "gap*pullcen":   v = p0(clique(r, 2, "gap")) * p0(pc)
        if kind == "near*pullraw":  v = p0(clique(r, 2, "near")) * p0(pr)
        if kind == "near*pullcen":  v = p0(clique(r, 2, "near")) * p0(pc)
        if kind == "near*against*pullraw": v = p0(clique(r, 2, "near")) * p0(clique(r, 2, "med")) * p0(pr)
        if kind == "near*against*pullcen": v = p0(clique(r, 2, "near")) * p0(clique(r, 2, "med")) * p0(pc)
        if kind == "against*pullcen": v = p0(clique(r, 2, "med")) * p0(pc)
        if kind == "gap+pullcen":   v = clique(r, 2, "gap") + pc
        r["_s"] = np.bincount(v.argmax(axis=1), minlength=v.shape[1])
        return -v.max(axis=1)
    return f

V = {k: comb(k) for k in ["gap*pullcen", "near*pullraw", "near*pullcen", "near*against*pullraw", "near*against*pullcen", "against*pullcen", "gap+pullcen"]}

if __name__ == "__main__":
  for d in ["nf_ton_iot_v2", "ciciot2023"]:
    zf, zc = np.load(f"{S}/{d}_flip.npz"), np.load(f"{S}/{d}_clean.npz")
    F = [{k: zf[k][i] for k in zf.files} for i in range(50)]
    Cn = [{k: zc[k][i] for k in zc.files} for i in range(50)]
    print(f"\n=== {d} ===")
    print(f"{'score':24s} AUC  | raw: att median / honest median, 5th, 1st pct | z<-3 att  hon | clean z<-3 | clean raw median 5th 1st pct min")
    for name, fn in V.items():
        aucs, a, h, fa, fh, fc, craw = [], [], [], [], [], [], []
        for r in F[10:]:
            s = fn(r); m = r["mal"]; aucs.append(auc(s, m)); a.extend(s[m == 1]); h.extend(s[m == 0])
            z = mad_z(s); fa.extend(z[m == 1] < -3); fh.extend(z[m == 0] < -3)
        for r in Cn:
            s = fn(r); fc.extend(mad_z(s) < -3); craw.extend(s)
        q = lambda x, p: np.quantile(x, p)
        print(f"{name:24s} {np.nanmean(aucs):.3f} | {np.median(a):+.3f} / {np.median(h):+.3f} {q(h,.05):+.3f} {q(h,.01):+.3f} | {np.mean(fa):6.1%} {np.mean(fh):5.1%} | {np.mean(fc):5.1%} | {np.median(craw):+.3f} {q(craw,.05):+.3f} {q(craw,.01):+.3f} {np.min(craw):+.3f}")
