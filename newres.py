from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt


from src.configs.paths import DATASET_DIR, RESULTS_DIR

# The newest dated campaign folder (YYYY-MM-DD) written by run_refined_queue.py for the current dataset.
_campaigns = sorted(p for p in RESULTS_DIR.glob("20??-??-??") if p.is_dir())
RESULTS_ROOT = _campaigns[-1] if _campaigns else RESULTS_DIR / "no-campaign-found"
OUTPUT_DIR = DATASET_DIR / "paper_analysis" / "plots" / "main"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_summary(relative_dir):
    path = RESULTS_ROOT / relative_dir / "summary.json"

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data["final_metrics"] if "final_metrics" in data else data


# ============================================================
# ROWS
# Same layout as previous heatmap:
#
# FedAvg 30%
# AL-CMT 30%
# FedAvg 50%
# AL-CMT 50%
# ============================================================

rows = [
    (
        "FedAvg — 30%",
        "02_poison_fraction/sign_flip/fedavg/poison_30"
    ),
    (
        "AL-CMT — 30%",
        "02_poison_fraction/sign_flip/robust/poison_30"
    ),
    (
        "FedAvg — 50%",
        "02_poison_fraction/sign_flip/fedavg/poison_50"
    ),
    (
        "AL-CMT — 50%",
        "02_poison_fraction/sign_flip/robust/poison_50"
    ),
]


# ============================================================
# COLUMNS
# ============================================================

metrics = [
    ("Accuracy", "val_accuracy"),
    ("Macro Precision", "macro_precision"),
    ("Macro Recall", "macro_recall"),
    ("Macro F1", "macro_f1"),
    ("Weighted F1", "weighted_f1"),
]


# ============================================================
# BUILD MATRIX
# ============================================================

matrix = []

for _, path in rows:

    data = read_summary(path)

    current_row = []

    for _, metric_key in metrics:

        if metric_key not in data:
            raise KeyError(
                f"{metric_key} not found in:\n{path}\n\n"
                f"Available keys:\n{list(data.keys())}"
            )

        current_row.append(
            float(data[metric_key])
        )

    matrix.append(current_row)


matrix = np.array(matrix)


# ============================================================
# HEATMAP
# ============================================================

plt.figure(figsize=(10, 5.5))

image = plt.imshow(
    matrix,
    aspect="auto",
    cmap="Blues",
    vmin=0,
    vmax=1
)

cbar = plt.colorbar(image)
cbar.set_label("Performance Score")


plt.xticks(
    np.arange(len(metrics)),
    [name for name, _ in metrics],
    rotation=20,
    ha="right"
)

plt.yticks(
    np.arange(len(rows)),
    [name for name, _ in rows]
)


# ============================================================
# CELL VALUES
# ============================================================

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):

        value = matrix[i, j]

        text_color = (
            "white"
            if value >= 0.75
            else "black"
        )

        plt.text(
            j,
            i,
            f"{value:.3f}",
            ha="center",
            va="center",
            color=text_color,
            fontsize=10,
            fontweight="bold"
        )


plt.xlabel("Evaluation Metric")

plt.ylabel(
    "Aggregation Method / Malicious Clients"
)

plt.title(
    "Sign-Flipping Attack Performance at 30% and 50% Malicious Clients",
    fontsize=13,
    fontweight="bold"
)

plt.tight_layout()


# ============================================================
# SAVE
# ============================================================

output = (
    OUTPUT_DIR
    / "signflip_30_50_heatmap.png"
)

plt.savefig(
    output,
    dpi=400,
    bbox_inches="tight"
)

plt.close()

print(f"Saved heatmap to:\n{output}")