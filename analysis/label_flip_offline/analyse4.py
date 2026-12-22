"""Group rule: an entry counts only when several clients deviate on it together."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from analyse import auc, mad_z
from analyse2 import transfer, zcols, offdiag
S = sys.argv[1]

def group_score(r, zmin, support, amin=0.0, use="transfer"):
    X = offdiag(transfer(r)) if use == "transfer" else -r["db"].astype(np.float64)     # bias: LOW is suspicious
    Z = zcols(X)
    dev = (Z > zmin) & ((X > amin) if use == "transfer" else True)
    ok = dev.sum(axis=0) >= support                    # entries where a group deviates
    if not ok.any():
        return np.zeros(len(X)), None
    Zs = np.where(dev[:, ok], Z[:, ok], 0.0)
    return -Zs.max(axis=1), ok

for d in ["nf_ton_iot_v2", "ciciot2023"]:
    zf, zc = np.load(f"{S}/{d}_flip.npz"), np.load(f"{S}/{d}_clean.npz")
    F = [{k: zf[k][i] for k in zf.files} for i in range(50)]
    Cn = [{k: zc[k][i] for k in zc.files} for i in range(50)]
    print(f"\n=== {d} ===   flagged = deviates on an entry where >= support clients deviate")
    print("signal    zmin support | flip 11-50: attackers  honest | flip 1-10 honest | clean 1-50 honest | clean 11-50")
    for use in ("transfer", "bias"):
        for zmin in (3, 4, 5, 6):
            for support in (3, 4):
                def rate(runs, m):
                    f, n = 0, 0
                    for r in runs:
                        s, _ = group_score(r, zmin, support, use=use)
                        sel = r["mal"] == m if m is not None else np.ones(len(s), bool)
                        f += (s[sel] < 0).sum(); n += sel.sum()
                    return f / max(n, 1)
                print(f"{use:9s} {zmin:4d} {support:7d} | {rate(F[10:], 1):20.1%} {rate(F[10:], 0):7.1%} | {rate(F[:10], None):16.1%} | {rate(Cn, None):17.1%} | {rate(Cn[10:], None):6.1%}")
