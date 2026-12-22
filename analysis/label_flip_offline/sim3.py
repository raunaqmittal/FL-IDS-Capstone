"""Does the capped-simplex step hand weight back to low-reputation clients? Compare with a cap that keeps ratios."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, ".")
from analyse import mad_z, s_robust, s_perclass
from src.components.server.aggregator import update_ema, temperature_scaled_softmax, project_capped_simplex
from src.components.server.perclass_aggregator import flip_pair_scores
S = sys.argv[1]

def proportional_cap(v, cap):
    """Cap the largest weights and share what is cut off among the others in proportion to their weight."""
    w = v / v.sum()
    for _ in range(len(w)):
        over = w > cap + 1e-12
        if not over.any():
            break
        w[over] = cap
        free = ~(w >= cap - 1e-12)
        if w[free].sum() <= 0:
            break
        w[free] *= (1 - (~free).sum() * cap) / w[free].sum()
    return w

def run(R, fn, weights):
    rep, share, low = {}, [], []
    for r in R:
        z = fn(r)
        rp = update_ema(rep, [str(i) for i in r["ids"]], z, 0.9, 0.0, -3.0)
        w = weights(temperature_scaled_softmax(rp, 2.0))
        m = r["mal"] == 1
        if r["round"] >= 11:
            share.append(w[m].sum())
        low.append((w < 0.5 / len(w)).mean())
    return np.mean(share), np.mean(share[-20:]), np.mean(low)

fp = lambda r: flip_pair_scores(r["dW"], r["gW"])
print("softmax example: 14 honest reputations spread around 0, 6 attackers at -2")
rp = np.concatenate([np.linspace(-0.6, 0.6, 14), np.full(6, -2.0)])
sm = temperature_scaled_softmax(rp, 2.0)
print("  attacker weight share: softmax only %.3f | capped simplex %.3f | proportional cap %.3f" % (sm[14:].sum(), project_capped_simplex(sm, 1/14)[14:].sum(), proportional_cap(sm, 1/14)[14:].sum()))
for d in ["nf_ton_iot_v2", "ciciot2023"]:
    zf, zc = np.load(f"{S}/{d}_flip.npz"), np.load(f"{S}/{d}_clean.npz")
    F = [{k: zf[k][i] for k in zf.files} for i in range(50)]
    Cn = [{k: zc[k][i] for k in zc.files} for i in range(50)]
    print(f"\n=== {d} ===  attacker weight share rounds 11-50 / 31-50 (they are 0.31 of the clients); clean: clients under half weight")
    for name, fn in [("robust", lambda r: mad_z(s_robust(r))), ("perclass", lambda r: mad_z(s_perclass(r))), ("flippair", fp)]:
        for wname, wf in [("capped simplex (current)", lambda v: project_capped_simplex(v, 1 / 14)), ("softmax only, no cap", lambda v: v), ("proportional cap", lambda v: proportional_cap(v, 1 / 14))]:
            a = run(F, fn, wf); c = run(Cn, fn, wf)
            print(f"{name:9s} {wname:26s} {a[0]:.3f} / {a[1]:.3f}   clean under half weight {c[2]:5.1%}")
