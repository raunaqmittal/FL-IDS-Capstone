import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from analyse import unit
from analyse2 import transfer
S = sys.argv[1]
np.set_printoptions(precision=2, suppress=True, linewidth=220)
for d in ["nf_ton_iot_v2", "ciciot2023"]:
    z = np.load(f"{S}/{d}_flip.npz"); r = {k: z[k][20] for k in z.files}
    A = transfer(r); U = unit(r["dW"].astype(np.float64)); m = r["mal"] == 1
    rn = np.linalg.norm(r["dW"], axis=2)
    print(f"\n== {d} round 21")
    print("attackers: benign row vs each class direction\n", A[m, 0]); print("attackers: ddos row vs each class direction\n", A[m, 2])
    print("honest median: benign row\n", np.median(A[~m, 0], axis=0)); print("honest median: ddos row\n", np.median(A[~m, 2], axis=0))
    print("cos(benign row, ddos row): attackers", np.einsum("kd,kd->k", U[m, 0], U[m, 2]), "honest", np.sort(np.einsum("kd,kd->k", U[~m, 0], U[~m, 2])))
    print("row norms / client mean row norm: attackers benign", (rn[m, 0] / rn[m].mean(1)), "ddos", (rn[m, 2] / rn[m].mean(1)))
    print("honest benign", np.sort(rn[~m, 0] / rn[~m].mean(1)), "ddos", np.sort(rn[~m, 2] / rn[~m].mean(1)))
    print("bias update: attackers\n", r["db"][m] * 1000, "\nhonest median\n", np.median(r["db"][~m], axis=0) * 1000)
    # cross-client similarity of the benign row and of the ddos row
    for row in (0, 2):
        Sim = U[:, row] @ U[:, row].T
        print(f"row {row}: attacker-attacker cos {Sim[np.ix_(m, m)][np.triu_indices(m.sum(), 1)].mean():+.2f}, honest-honest {Sim[np.ix_(~m, ~m)][np.triu_indices((~m).sum(), 1)].mean():+.2f}, attacker-honest {Sim[np.ix_(m, ~m)].mean():+.2f}")
