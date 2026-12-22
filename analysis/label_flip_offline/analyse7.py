"""Colluders are too alike: on the flipped class row, attackers form a tight group that goes against the majority."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from analyse import auc, mad_z, unit
S = sys.argv[1]

def row_sims(r):
    U = unit(r["dW"].astype(np.float64))                       # K x C x D
    return np.einsum("kcd,jcd->ckj", U, U)                     # C x K x K

def clique(r, nth=2, mode="gap"):
    """Per class row: similarity to my nth closest client, minus my median similarity to everyone."""
    Sm = row_sims(r); C, K, _ = Sm.shape
    out = np.zeros((K, C))
    for c in range(C):
        s = Sm[c].copy(); np.fill_diagonal(s, np.nan)
        srt = np.sort(s, axis=1)                               # NaN goes last
        near = srt[:, K - 1 - nth]                             # nth largest
        med = np.nanmedian(s, axis=1)
        out[:, c] = {"gap": near - med, "near": near, "med": -med, "prod": np.maximum(near, 0) * np.maximum(-med, 0)}[mode]
    return out

def mk(nth, mode, true=False):
    def f(r):
        g = clique(r, nth, mode)
        return -g[:, 2] if true else -g.max(axis=1)
    return f

V = {}
for mode in ("gap", "near", "med", "prod"):
    for nth in (2, 3):
        V[f"{mode} nth={nth} [true row]"] = mk(nth, mode, True)
        V[f"{mode} nth={nth} blind max over rows"] = mk(nth, mode)

for d in (["nf_ton_iot_v2", "ciciot2023"] if __name__ == "__main__" else []):
    zf, zc = np.load(f"{S}/{d}_flip.npz"), np.load(f"{S}/{d}_clean.npz")
    F = [{k: zf[k][i] for k in zf.files} for i in range(50)]
    Cn = [{k: zc[k][i] for k in zc.files} for i in range(50)]
    print(f"\n=== {d} ===")
    print(f"{'score':34s} AUC  | raw: att median / honest median, honest 1st pct | z<-3 att  hon | clean z<-3 | clean raw 1st pct, min")
    for name, fn in V.items():
        aucs, a, h, fa, fh, fc, craw = [], [], [], [], [], [], []
        for r in F[10:]:
            s = fn(r); m = r["mal"]; aucs.append(auc(s, m)); a.extend(s[m == 1]); h.extend(s[m == 0])
            z = mad_z(s); fa.extend(z[m == 1] < -3); fh.extend(z[m == 0] < -3)
        for r in Cn:
            s = fn(r); fc.extend(mad_z(s) < -3); craw.extend(s)
        print(f"{name:34s} {np.nanmean(aucs):.3f} | {np.median(a):+.2f} / {np.median(h):+.2f} {np.quantile(h, 0.01):+.2f} | {np.mean(fa):6.1%} {np.mean(fh):5.1%} | {np.mean(fc):5.1%} | {np.quantile(craw, 0.01):+.2f} {np.min(craw):+.2f}")
