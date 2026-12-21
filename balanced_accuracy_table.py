from pathlib import Path
import pandas as pd
import numpy as np


from src.configs.paths import DATASET_DIR, RESULTS_DIR

# The newest dated campaign folder (YYYY-MM-DD) written by run_refined_queue.py for the current dataset.
_campaigns = sorted(p for p in RESULTS_DIR.glob("20??-??-??") if p.is_dir())
RESULTS_ROOT = _campaigns[-1] if _campaigns else RESULTS_DIR / "no-campaign-found"
OUTPUT_DIR = DATASET_DIR / "paper_analysis" / "tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def load_final_confusion_matrix(relative_dir):
    path = RESULTS_ROOT / relative_dir / "confusion_matrix_final.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path, index_col=0)

    return df.to_numpy(dtype=float)


def balanced_accuracy_from_cm(cm):
    tp = np.diag(cm)
    fn = cm.sum(axis=1) - tp

    recalls = []

    for i in range(len(tp)):
        denom = tp[i] + fn[i]

        if denom > 0:
            recalls.append(tp[i] / denom)

    return np.mean(recalls)


# ============================================================
# EXPERIMENTS TO INCLUDE
# ============================================================

experiments = [
    # Clean
    (
        "Clean",
        "FedAvg",
        "01_clean_baseline/fedavg/layernorm"
    ),
    (
        "Clean",
        "AL-CMT",
        "01_clean_baseline/robust/layernorm"
    ),

    # Label flip
    (
        "Label Flip 10%",
        "FedAvg",
        "02_poison_fraction/label_flip/fedavg/poison_10"
    ),
    (
        "Label Flip 10%",
        "AL-CMT",
        "02_poison_fraction/label_flip/robust/poison_10"
    ),

    (
        "Label Flip 30%",
        "FedAvg",
        "02_poison_fraction/label_flip/fedavg/poison_30"
    ),
    (
        "Label Flip 30%",
        "AL-CMT",
        "02_poison_fraction/label_flip/robust/poison_30"
    ),

    (
        "Label Flip 50%",
        "FedAvg",
        "02_poison_fraction/label_flip/fedavg/poison_50"
    ),
    (
        "Label Flip 50%",
        "AL-CMT",
        "02_poison_fraction/label_flip/robust/poison_50"
    ),

    # Sign flip
    (
        "Sign Flip 10%",
        "FedAvg",
        "02_poison_fraction/sign_flip/fedavg/poison_10"
    ),
    (
        "Sign Flip 10%",
        "AL-CMT",
        "02_poison_fraction/sign_flip/robust/poison_10"
    ),

    (
        "Sign Flip 30%",
        "FedAvg",
        "02_poison_fraction/sign_flip/fedavg/poison_30"
    ),
    (
        "Sign Flip 30%",
        "AL-CMT",
        "02_poison_fraction/sign_flip/robust/poison_30"
    ),

    (
        "Sign Flip 50%",
        "FedAvg",
        "02_poison_fraction/sign_flip/fedavg/poison_50"
    ),
    (
        "Sign Flip 50%",
        "AL-CMT",
        "02_poison_fraction/sign_flip/robust/poison_50"
    ),

    # Strong sign flip
    (
        "Sign Flip γ=5",
        "FedAvg",
        "04_sign_flip_scale/scale_5p0/fedavg"
    ),
    (
        "Sign Flip γ=5",
        "AL-CMT",
        "04_sign_flip_scale/scale_5p0/robust"
    ),

    (
        "Sign Flip γ=10",
        "FedAvg",
        "04_sign_flip_scale/scale_10p0/fedavg"
    ),
    (
        "Sign Flip γ=10",
        "AL-CMT",
        "04_sign_flip_scale/scale_10p0/robust"
    ),
]


# ============================================================
# CALCULATE BALANCED ACCURACY
# ============================================================

rows = []

for scenario, method, path in experiments:
    cm = load_final_confusion_matrix(path)

    bal_acc = balanced_accuracy_from_cm(cm)

    rows.append({
        "Scenario": scenario,
        "Method": method,
        "Balanced Accuracy": bal_acc
    })


df = pd.DataFrame(rows)


# ============================================================
# CREATE COMPARISON TABLE
# ============================================================

pivot = df.pivot(
    index="Scenario",
    columns="Method",
    values="Balanced Accuracy"
).reset_index()

pivot["Absolute Gain"] = (
    pivot["AL-CMT"] - pivot["FedAvg"]
)

pivot["Relative Gain (%)"] = (
    (pivot["AL-CMT"] - pivot["FedAvg"])
    / pivot["FedAvg"]
    * 100
)

pivot = pivot[
    [
        "Scenario",
        "FedAvg",
        "AL-CMT",
        "Absolute Gain",
        "Relative Gain (%)"
    ]
]


# ============================================================
# ROUND VALUES
# ============================================================

for col in [
    "FedAvg",
    "AL-CMT",
    "Absolute Gain",
]:
    pivot[col] = pivot[col].round(4)

pivot["Relative Gain (%)"] = (
    pivot["Relative Gain (%)"].round(2)
)


# ============================================================
# SAVE
# ============================================================

output = OUTPUT_DIR / "balanced_accuracy_comparison.csv"

pivot.to_csv(
    output,
    index=False
)

print("\nBalanced Accuracy Table:\n")
print(pivot.to_string(index=False))

print(f"\nSaved to:\n{output}")