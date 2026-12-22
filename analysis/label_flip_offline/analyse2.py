"""Blind versions (the server does not know which classes are flipped)."""
import sys
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, sys.argv[1])
from analyse import auc, mad_z, unit, consensus
S = sys.argv[1]

def transfer(r):
    """A[k, t, s] = cosine between client k's update of row t and the (centred) global row of class s."""
    gW = r["gW"].astype(np.float64)
    return np.einsum("ktd,sd->kts", unit(r["dW"].astype(np.float64)), unit(gW - gW.mean(0, keepdims=True)))

def zcols(x):          # robust z per column (over clients)
    med = np.median(x, axis=0)
    return 0.6745 * (x - med) / (np.median(np.abs(x - med), axis=0) + 1e-9)

def offdiag(A):
    C = A.shape[1]
    return A[:, ~np.eye(C, dtype=bool)]            # K x C(C-1)

def v_transfer_max(r):       # worst entry: a row moving toward ANOTHER class's direction more than the cohort does
    return -zcols(offdiag(transfer(r))).max(axis=1)
def v_transfer_max_rez(r):
    return mad_z(v_transfer_max(r))
def v_transfer_raw_max(r):   # no per-entry z: just the largest raw cosine toward another class
    return -offdiag(transfer(r)).max(axis=1)
def v_transfer_cos(r):       # cosine consensus on the off-diagonal transfer entries
    return consensus(offdiag(transfer(r)))
def v_bias_min(r):
    return zcols(r["db"].astype(np.float64)).min(axis=1)
def v_bias_cos(r):
    return consensus(r["db"].astype(np.float64))
def v_bias_cos_centered(r):
    db = r["db"].astype(np.float64)
    return consensus(db - np.median(db, axis=0))
def v_transfer_centered_cos(r):   # remove what everybody does, then compare directions
    A = offdiag(transfer(r))
    return consensus(A - np.median(A, axis=0))
def v_dW_centered_cos(r):         # same idea on the raw final layer (robust with the median update removed)
    d = r["dW"].reshape(len(r["dW"]), -1).astype(np.float64)
    return consensus(d - np.median(d, axis=0))
def v_transfer_l2(r):             # distance of transfer entries from the cohort median
    A = offdiag(transfer(r))
    return -np.linalg.norm(A - np.median(A, axis=0), axis=1)
def v_transfer_top_entry(r):      # pick the entry with the biggest upper-tail gap, score by it
    Z = zcols(offdiag(transfer(r)))
    j = np.argmax(np.sort(Z, axis=0)[-4])      # entry where the 4th-largest z is biggest (a group, not one client)
    return -Z[:, j]

V = {"transfer: max entry z": v_transfer_max, "transfer: max entry z, re-standardised": v_transfer_max_rez,
     "transfer: max raw cosine": v_transfer_raw_max, "transfer: cosine consensus": v_transfer_cos,
     "transfer: centred cosine consensus": v_transfer_centered_cos, "transfer: L2 from median": v_transfer_l2,
     "transfer: entry with a deviating group": v_transfer_top_entry,
     "final layer: centred cosine consensus": v_dW_centered_cos,
     "bias: min class z": v_bias_min, "bias: cosine consensus": v_bias_cos, "bias: centred cosine": v_bias_cos_centered}

for d in (["nf_ton_iot_v2", "ciciot2023"] if __name__ == "__main__" else []):
    zf, zc = np.load(f"{S}/{d}_flip.npz"), np.load(f"{S}/{d}_clean.npz")
    F = [{k: zf[k][i] for k in zf.files} for i in range(50)]
    Cn = [{k: zc[k][i] for k in zc.files} for i in range(50)]
    print(f"\n=== {d} ===\n{'score':42s} AUC  | flip run z<-3: att   hon | clean run z<-3 | z<-4: att  hon  clean")
    for name, fn in V.items():
        aucs, fl = [], {(-3, 1): [], (-3, 0): [], (-4, 1): [], (-4, 0): []}
        for r in F[10:]:
            s = fn(r); aucs.append(auc(s, r["mal"])); z = mad_z(s)
            for t in (-3, -4):
                for m in (0, 1):
                    fl[(t, m)].extend(z[r["mal"] == m] < t)
        cl3, cl4 = [], []
        for r in Cn:
            z = mad_z(fn(r)); cl3.extend(z < -3); cl4.extend(z < -4)
        print(f"{name:42s} {np.nanmean(aucs):.3f} | {np.mean(fl[(-3,1)]):14.1%} {np.mean(fl[(-3,0)]):5.1%} | {np.mean(cl3):13.1%} | {np.mean(fl[(-4,1)]):9.1%} {np.mean(fl[(-4,0)]):5.1%} {np.mean(cl4):5.1%}")
