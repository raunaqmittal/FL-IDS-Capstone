"""Can the server find the flipped pair blindly? Look for the transfer entry where a GROUP of clients splits off."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from analyse import auc, mad_z
from analyse2 import transfer
S = sys.argv[1]

def split_stat(x, min_group=3):
    """Best split of sorted x into low/high groups: gap between the groups over the spread inside them."""
    x = np.sort(x); n = len(x); best = (0.0, None)
    for i in range(n - min_group, n // 2, -1):       # the high group is the minority: sizes min_group .. n/2-1
        lo, hi = x[:i], x[i:]
        within = np.sqrt((lo.var() * len(lo) + hi.var() * len(hi)) / n) + 1e-9
        d = (hi.mean() - lo.mean()) / within
        if d > best[0]:
            best = (d, (x[i - 1] + x[i]) / 2)
    return best

for d in ["nf_ton_iot_v2", "ciciot2023"]:
    zf, zc = np.load(f"{S}/{d}_flip.npz"), np.load(f"{S}/{d}_clean.npz")
    F = [{k: zf[k][i] for k in zf.files} for i in range(50)]
    Cn = [{k: zc[k][i] for k in zc.files} for i in range(50)]
    print(f"\n=== {d} ===")
    r = F[20]; A = transfer(r)
    print("round 21, entry (benign row -> ddos direction): attackers", np.round(np.sort(A[r['mal']==1, 0, 2]), 2), "honest", np.round(np.sort(A[r['mal']==0, 0, 2]), 2))
    for label, runs in (("flip 11-50", F[10:]), ("flip 1-10 (no attack yet)", F[:10]), ("clean 11-50", Cn[10:])):
        true_rank, top_d, true_d, hit, tp, fp, na, nh = [], [], [], 0, 0, 0, 0, 0
        for r in runs:
            A = transfer(r); C = A.shape[1]
            D = np.zeros((C, C)); T = np.zeros((C, C))
            for t in range(C):
                for s in range(C):
                    if t != s:
                        D[t, s], T[t, s] = split_stat(A[:, t, s])
            t, s = np.unravel_index(np.argmax(D), D.shape)
            hit += (t, s) == (0, 2)
            true_rank.append((D > D[0, 2]).sum() + 1); top_d.append(D.max()); true_d.append(D[0, 2])
            flag = A[:, t, s] > T[t, s]
            tp += flag[r["mal"] == 1].sum(); fp += flag[r["mal"] == 0].sum(); na += (r["mal"] == 1).sum(); nh += (r["mal"] == 0).sum()
        print(f"{label:28s} true pair picked {hit}/{len(runs)}, median rank of true pair {np.median(true_rank):.0f}, "
              f"top split stat: median {np.median(top_d):.1f} min {np.min(top_d):.1f} max {np.max(top_d):.1f}; true-pair stat median {np.median(true_d):.1f}; "
              f"high-group = attackers {tp}/{na}, honest {fp}/{nh}")
