"""Offline test: how well does each candidate score separate label flippers from honest clients?"""
import sys
import numpy as np
from scipy.stats import rankdata

S = sys.argv[1]
EPS = 1e-12


def cos_matrix(v):
    v = v.reshape(len(v), -1).astype(np.float64)
    n = np.linalg.norm(v, axis=1)
    return v @ v.T / (np.outer(n, n) + EPS)


def mad_z(x):
    med = np.median(x)
    return 0.6745 * (x - med) / (np.median(np.abs(x - med)) + 1e-9)


def consensus(v):
    return np.median(cos_matrix(v), axis=1)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + EPS)


# ---- candidate raw scores (low = suspicious), each from one round ----
def s_robust(r):
    return consensus(r["dW"])


def s_perclass(r):
    C = r["dW"].shape[1]
    rows = np.column_stack([mad_z(consensus(r["dW"][:, c])) for c in range(C)])
    return rows.min(axis=1)


def pair_scores(r):
    dW, gW = r["dW"].astype(np.float64), r["gW"].astype(np.float64)
    W_hat = unit(gW - gW.mean(axis=0, keepdims=True))
    U = unit(dW)
    align = np.einsum("kcd,sd->kcs", U, W_hat)          # align[k, c, s] = <u_kc, w_s>
    inter = np.einsum("ksd,ktd->kst", U, U)
    idx = np.arange(dW.shape[1])
    src_away = np.maximum(0, -align[:, idx, idx])        # (K, s)
    tgt_toward = np.maximum(0, align.transpose(0, 2, 1))  # [k, s, t] = <u_kt, w_s>
    anti = np.maximum(0, -inter)
    p = src_away[:, :, None] * tgt_toward * anti
    p[:, idx, idx] = 0
    return p, src_away, tgt_toward, anti


def s_triple(r, q=0.85):
    p = pair_scores(r)[0]
    pq = np.quantile(p, q, axis=0)
    s, t = np.unravel_index(np.argmax(pq), pq.shape)
    r["_pair"] = (int(s), int(t))
    return -p[:, s, t]


def s_triple_oracle(r):
    return -pair_scores(r)[0][:, 2, 0]


def s_src_away_oracle(r):          # only: source row pushed away from its own global row
    return -pair_scores(r)[1][:, 2]


def s_tgt_toward_oracle(r):
    return -pair_scores(r)[2][:, 2, 0]


def s_bias_oracle(r):               # bias of source down, bias of target up (relative to cohort median)
    db = r["db"].astype(np.float64)
    return db[:, 2] - db[:, 0]


def s_bias_src(r):
    return r["db"][:, 2].astype(np.float64)


def lf_rows(r):
    """LFighter: the two class rows that moved most, summed over clients."""
    mag = np.linalg.norm(r["dW"].astype(np.float64).sum(axis=0), axis=1)   # norm of the summed row update
    return np.argsort(mag)[-2:]


def s_lfighter_cos(r):
    rows = lf_rows(r)
    r["_lf"] = tuple(int(x) for x in rows)
    return consensus(r["dW"][:, rows])


def s_lf_abs(r):
    rows = np.argsort(np.linalg.norm(r["dW"].astype(np.float64), axis=2).sum(axis=0))[-2:]
    return consensus(r["dW"][:, rows])


def s_pair_oracle_cos(r):
    return consensus(r["dW"][:, [2, 0]])


def s_row_src_cos(r):
    return consensus(r["dW"][:, 2])


def s_proj_matrix(r):
    """Client's C x C matrix of <update row c, centred global row s>; cosine consensus on it."""
    dW, gW = r["dW"].astype(np.float64), r["gW"].astype(np.float64)
    W_hat = unit(gW - gW.mean(axis=0, keepdims=True))
    return consensus(np.einsum("kcd,sd->kcs", dW, W_hat))


def s_diag(r):
    """Sum over classes of how much each row moves AWAY from its own global row (normalised)."""
    align = np.einsum("kcd,sd->kcs", unit(r["dW"].astype(np.float64)), unit(r["gW"] - r["gW"].mean(0, keepdims=True)).astype(np.float64))
    idx = np.arange(align.shape[1])
    return align[:, idx, idx].min(axis=1)


CANDS = {
    "robust (flat cosine)": s_robust, "perclass (worst row z)": s_perclass,
    "triple product, pair by consensus": s_triple, "triple product, true pair": s_triple_oracle,
    "source row away from own global row [true s]": s_src_away_oracle,
    "target row toward source global row [true pair]": s_tgt_toward_oracle,
    "bias src - bias tgt [true pair]": s_bias_oracle, "bias src [true s]": s_bias_src,
    "LFighter rows (largest summed move), cosine": s_lfighter_cos,
    "two largest-norm rows, cosine": s_lf_abs,
    "cosine on true pair rows": s_pair_oracle_cos, "cosine on true source row": s_row_src_cos,
    "projection matrix cosine": s_proj_matrix, "min own-row alignment": s_diag,
}


def auc(scores, mal):
    """P(attacker score < honest score)."""
    a, h = scores[mal == 1], scores[mal == 0]
    if len(a) == 0 or len(h) == 0:
        return np.nan
    rk = rankdata(np.concatenate([a, h]))
    return 1 - (rk[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(h))


for d in (["nf_ton_iot_v2", "ciciot2023"] if __name__ == "__main__" else []):
    z = np.load(f"{S}/{d}_flip.npz")
    R = [{k: z[k][i] for k in z.files} for i in range(len(z["round"]))]
    print(f"\n=== {d}: label flip, rounds 11-50 ===")
    print(f"{'score':52s} AUC   z<-3: att  hon | corr(size) honest")
    for name, fn in CANDS.items():
        aucs, ta, th, na, nh, cs = [], 0, 0, 0, 0, []
        for r in R:
            if r["round"] < 11:
                continue
            s = fn(r)
            m = r["mal"]
            aucs.append(auc(s, m))
            flag = mad_z(s) < -3
            ta += flag[m == 1].sum(); na += (m == 1).sum(); th += flag[m == 0].sum(); nh += (m == 0).sum()
            hs = s[m == 0]
            if hs.std() > 0:
                cs.append(np.corrcoef(rankdata(hs), rankdata(r["n"][m == 0]))[0, 1])
        print(f"{name:52s} {np.nanmean(aucs):.3f}   {ta/na:5.1%} {th/nh:5.1%} | {np.mean(cs):+.2f}")
    pairs = [r.get("_pair") for r in R if r["round"] >= 11]
    print("consensus pair chosen (s,t) counts:", {p: pairs.count(p) for p in set(pairs)})
    lf = [r.get("_lf") for r in R if r["round"] >= 11]
    print("LFighter rows chosen:", {p: lf.count(p) for p in set(lf)})
