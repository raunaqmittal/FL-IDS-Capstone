from pathlib import Path
import shutil
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================

from src.configs.paths import DATASET_DIR, RESULTS_DIR

ALL_RESULTS_ROOT = RESULTS_DIR                   # artifacts/<dataset>/results, holds the dated campaign folders
OUTPUT_ROOT = DATASET_DIR / "paper_analysis"     # rebuilt from scratch on every run

PLOT_DATA = OUTPUT_ROOT / "plot_data"
TABLE_DATA = OUTPUT_ROOT / "table_data"

PLOTS = OUTPUT_ROOT / "plots"
MAIN_PLOTS = PLOTS / "main"
SENSITIVITY_PLOTS = PLOTS / "sensitivity"

TABLES = OUTPUT_ROOT / "tables"


# ============================================================
# REBUILD PAPER ANALYSIS FOLDER FROM SCRATCH
# ============================================================

if OUTPUT_ROOT.exists():
    print(f"Deleting old folder: {OUTPUT_ROOT}")
    shutil.rmtree(OUTPUT_ROOT)

for folder in [
    PLOT_DATA,
    TABLE_DATA,
    MAIN_PLOTS,
    SENSITIVITY_PLOTS,
    TABLES,
]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# FIND RESULTS ROOT
# ============================================================

def detect_results_root():
    if not ALL_RESULTS_ROOT.exists():
        raise FileNotFoundError(
            f"Could not find:\n{ALL_RESULTS_ROOT}"
        )

    candidates = []

    for p in ALL_RESULTS_ROOT.iterdir():
        if not p.is_dir():
            continue

        if (
            (p / "01_clean_baseline").exists()
            and (p / "02_poison_fraction").exists()
        ):
            candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            "Could not find completed experiment directory."
        )

    candidates.sort(
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )

    return candidates[0]


RESULTS_ROOT = detect_results_root()

print("=" * 80)
print("RESULTS DIRECTORY")
print(RESULTS_ROOT)
print("=" * 80)


# ============================================================
# DEFAULT REFERENCE CONFIGURATION
# ============================================================

DEFAULT_ALCMT = (
    "02_poison_fraction/"
    "label_flip/"
    "robust/"
    "poison_30"
)

DEFAULT_FEDAVG = (
    "02_poison_fraction/"
    "label_flip/"
    "fedavg/"
    "poison_30"
)


# ============================================================
# HELPERS
# ============================================================

def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_summary(relative_dir):
    path = RESULTS_ROOT / relative_dir / "summary.json"

    if not path.exists():
        raise FileNotFoundError(path)

    return read_json(path)


def get_final_metrics(relative_dir):
    data = read_summary(relative_dir)

    if "final_metrics" in data:
        return data["final_metrics"]

    return data


def find_value(data, possible_names):
    for name in possible_names:
        if name in data:
            return data[name]

    return None


def get_metric(relative_dir, possible_names):
    data = get_final_metrics(relative_dir)

    value = find_value(data, possible_names)

    if value is None:
        raise KeyError(
            f"\nMetric not found in {relative_dir}\n"
            f"Tried: {possible_names}\n"
            f"Available: {list(data.keys())}"
        )

    return float(value)


def macro_f1(relative_dir):
    return get_metric(
        relative_dir,
        ["macro_f1", "val_macro_f1"]
    )


def accuracy(relative_dir):
    return get_metric(
        relative_dir,
        ["val_accuracy", "accuracy"]
    )


def weighted_f1(relative_dir):
    return get_metric(
        relative_dir,
        ["weighted_f1", "val_weighted_f1"]
    )


def target_asr(relative_dir):
    return get_metric(
        relative_dir,
        [
            "target_to_benign_asr",
            "exact_targeted_asr",
            "source_to_benign_asr",
            "target_asr",
            "targeted_asr",
        ]
    )


def copy_file(relative_file, destination):
    src = RESULTS_ROOT / relative_file

    if not src.exists():
        print(f"[MISSING] {relative_file}")
        return

    dst = destination / relative_file

    dst.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(src, dst)


def read_rounds(relative_dir):
    path = RESULTS_ROOT / relative_dir / "rounds.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(path)


def find_column(df, candidates):
    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    raise KeyError(
        f"Could not find column from {candidates}\n"
        f"Available columns:\n{list(df.columns)}"
    )


def round_column(df):
    return find_column(
        df,
        ["round", "server_round", "rnd"]
    )


def macro_f1_column(df):
    return find_column(
        df,
        ["macro_f1", "val_macro_f1"]
    )


def accuracy_column(df):
    return find_column(
        df,
        ["val_accuracy", "accuracy"]
    )


def save_main(filename):
    path = MAIN_PLOTS / filename

    plt.tight_layout()
    plt.savefig(
        path,
        dpi=400,
        bbox_inches="tight"
    )
    plt.close()

    print(f"[PLOT] {path.name}")


def save_sensitivity(filename):
    path = SENSITIVITY_PLOTS / filename

    plt.tight_layout()
    plt.savefig(
        path,
        dpi=400,
        bbox_inches="tight"
    )
    plt.close()

    print(f"[PLOT] {path.name}")


def setup_plot(
    title,
    xlabel="Federated Learning Round",
    ylabel="Macro F1"
):
    plt.figure(figsize=(8.5, 5.5))

    plt.title(
        title,
        fontsize=13,
        fontweight="bold"
    )

    plt.xlabel(
        xlabel,
        fontsize=11
    )

    plt.ylabel(
        ylabel,
        fontsize=11
    )

    plt.grid(
        alpha=0.25,
        linestyle="--"
    )


# ============================================================
# COPY SOURCE DATA
# ============================================================

def copy_plot_sources():

    print("\nCOPYING PLOT SOURCES...")

    # --------------------------------------------------------
    # Poison fraction
    # --------------------------------------------------------

    for attack in [
        "label_flip",
        "sign_flip"
    ]:
        for strategy in [
            "fedavg",
            "robust"
        ]:
            for poison in [
                10,
                30,
                50
            ]:

                base = (
                    f"02_poison_fraction/"
                    f"{attack}/"
                    f"{strategy}/"
                    f"poison_{poison}"
                )

                copy_file(
                    f"{base}/summary.json",
                    PLOT_DATA
                )

                copy_file(
                    f"{base}/rounds.csv",
                    PLOT_DATA
                )

    # --------------------------------------------------------
    # Target families
    # --------------------------------------------------------

    families = [
        "ddos",
        "dos",
        "bot",
        "brute_force",
        "infiltration",
        "injection"
    ]

    for family in families:
        for strategy in [
            "fedavg",
            "robust"
        ]:
            for poison in [
                30,
                50
            ]:

                base = (
                    f"03_target_family/"
                    f"{family}/"
                    f"{strategy}/"
                    f"poison_{poison}"
                )

                copy_file(
                    f"{base}/summary.json",
                    PLOT_DATA
                )

                copy_file(
                    f"{base}/rounds.csv",
                    PLOT_DATA
                )

    # --------------------------------------------------------
    # Sign flip scale
    # --------------------------------------------------------

    for scale in [
        "0p5",
        "1p0",
        "2p0",
        "5p0",
        "10p0"
    ]:
        for strategy in [
            "fedavg",
            "robust"
        ]:

            base = (
                f"04_sign_flip_scale/"
                f"scale_{scale}/"
                f"{strategy}"
            )

            copy_file(
                f"{base}/summary.json",
                PLOT_DATA
            )

            copy_file(
                f"{base}/rounds.csv",
                PLOT_DATA
            )

            if strategy == "robust":
                copy_file(
                    f"{base}/client_detection.csv",
                    PLOT_DATA
                )

    # --------------------------------------------------------
    # Training hyperparameters
    # --------------------------------------------------------

    hp = [
        "learning_rate/lr_0p0005",
        "learning_rate/lr_0p002",

        "local_epochs/epochs_1",
        "local_epochs/epochs_5",

        "gradient_clip/clip_0p5",
        "gradient_clip/clip_2",

        "batch_size/batch_1024",

        "normalization/batchnorm"
    ]

    for experiment in hp:

        base = (
            "05_training_hyperparams/"
            + experiment
        )

        copy_file(
            f"{base}/summary.json",
            PLOT_DATA
        )

        copy_file(
            f"{base}/rounds.csv",
            PLOT_DATA
        )

    # --------------------------------------------------------
    # AL-CMT ablations
    # --------------------------------------------------------

    ablations = [
        "ema/ema_0p7",
        "ema/ema_0p95",

        "temperature/temp_0p5",
        "temperature/temp_1",

        "mad_threshold/mad_minus2",

        "byzantine_fraction/byz_0p5"
    ]

    for experiment in ablations:

        base = (
            "06_alcmt_ablation/"
            + experiment
        )

        copy_file(
            f"{base}/summary.json",
            PLOT_DATA
        )

        copy_file(
            f"{base}/rounds.csv",
            PLOT_DATA
        )

    # --------------------------------------------------------
    # Non-IID
    # --------------------------------------------------------

    for alpha in [
        "0p1",
        "0p3",
        "1p0"
    ]:
        for strategy in [
            "fedavg",
            "robust"
        ]:

            base = (
                f"09_non_iid/"
                f"alpha_{alpha}/"
                f"{strategy}"
            )

            copy_file(
                f"{base}/summary.json",
                PLOT_DATA
            )

            copy_file(
                f"{base}/rounds.csv",
                PLOT_DATA
            )


# ============================================================
# COPY TABLE DATA
# ============================================================

def copy_table_sources():

    print("\nCOPYING TABLE SOURCES...")

    for strategy in [
        "fedavg",
        "robust"
    ]:
        for norm in [
            "batchnorm",
            "layernorm"
        ]:

            base = (
                f"01_clean_baseline/"
                f"{strategy}/"
                f"{norm}"
            )

            copy_file(
                f"{base}/summary.json",
                TABLE_DATA
            )

    for strategy in [
        "fedavg",
        "robust"
    ]:

        copy_file(
            f"01_clean_baseline/"
            f"{strategy}/"
            f"layernorm/"
            f"family_metrics.csv",
            TABLE_DATA
        )

    # Runtime
    for clients in [
        10,
        20
    ]:
        for strategy in [
            "fedavg",
            "robust"
        ]:

            base = (
                f"08_runtime/"
                f"client_scaling/"
                f"clients_{clients}/"
                f"{strategy}"
            )

            for filename in [
                "summary.json",
                "runtime.csv",
                "rounds.csv"
            ]:

                copy_file(
                    f"{base}/{filename}",
                    TABLE_DATA
                )


# ============================================================
# GENERIC ROUND-BY-ROUND PLOT
# ============================================================

def plot_round_curves(
    experiments,
    title,
    filename,
    save_function=save_main,
    ylabel="Macro F1"
):
    setup_plot(
        title,
        ylabel=ylabel
    )

    for label, path in experiments:

        df = read_rounds(path)

        rcol = round_column(df)

        if ylabel == "Macro F1":
            ycol = macro_f1_column(df)
        else:
            ycol = accuracy_column(df)

        plt.plot(
            df[rcol],
            df[ycol],
            linewidth=2,
            label=label
        )

    plt.legend(
        fontsize=9,
        frameon=True
    )

    save_function(filename)


# ============================================================
# MAIN FIGURE 1
# LABEL FLIP — SIX CURVES
# ============================================================

def plot_label_flip_rounds():

    experiments = []

    for poison in [
        10,
        30,
        50
    ]:

        experiments.append(
            (
                f"FedAvg — {poison}%",
                f"02_poison_fraction/"
                f"label_flip/"
                f"fedavg/"
                f"poison_{poison}"
            )
        )

    for poison in [
        10,
        30,
        50
    ]:

        experiments.append(
            (
                f"AL-CMT — {poison}%",
                f"02_poison_fraction/"
                f"label_flip/"
                f"robust/"
                f"poison_{poison}"
            )
        )

    plot_round_curves(
        experiments,
        "Label-Flipping Robustness Across Malicious Client Fractions",
        "fig01_label_flip_roundwise.png"
    )


# ============================================================
# MAIN FIGURE 2
# SIGN FLIP PARTICIPATION — SIX CURVES
# ============================================================

def plot_sign_flip_fraction_rounds():

    experiments = []

    for poison in [
        10,
        30,
        50
    ]:

        experiments.append(
            (
                f"FedAvg — {poison}%",
                f"02_poison_fraction/"
                f"sign_flip/"
                f"fedavg/"
                f"poison_{poison}"
            )
        )

    for poison in [
        10,
        30,
        50
    ]:

        experiments.append(
            (
                f"AL-CMT — {poison}%",
                f"02_poison_fraction/"
                f"sign_flip/"
                f"robust/"
                f"poison_{poison}"
            )
        )

    plot_round_curves(
        experiments,
        "Sign-Flipping Robustness Across Malicious Client Fractions",
        "fig02_sign_flip_fraction_roundwise.png"
    )


# ============================================================
# MAIN FIGURE 3
# FEDAVG SIGN FLIP GAMMA — FIVE CURVES
# ============================================================

def plot_fedavg_gamma_rounds():

    scales = [
        ("γ = 0.5", "0p5"),
        ("γ = 1", "1p0"),
        ("γ = 2", "2p0"),
        ("γ = 5", "5p0"),
        ("γ = 10", "10p0")
    ]

    experiments = []

    for label, folder in scales:

        experiments.append(
            (
                label,
                f"04_sign_flip_scale/"
                f"scale_{folder}/"
                f"fedavg"
            )
        )

    plot_round_curves(
        experiments,
        "FedAvg under Increasing Sign-Flip Attack Strength",
        "fig03_fedavg_sign_flip_gamma.png"
    )


# ============================================================
# MAIN FIGURE 4
# AL-CMT SIGN FLIP GAMMA — FIVE CURVES
# ============================================================

def plot_alcmt_gamma_rounds():

    scales = [
        ("γ = 0.5", "0p5"),
        ("γ = 1", "1p0"),
        ("γ = 2", "2p0"),
        ("γ = 5", "5p0"),
        ("γ = 10", "10p0")
    ]

    experiments = []

    for label, folder in scales:

        experiments.append(
            (
                label,
                f"04_sign_flip_scale/"
                f"scale_{folder}/"
                f"robust"
            )
        )

    plot_round_curves(
        experiments,
        "AL-CMT under Increasing Sign-Flip Attack Strength",
        "fig04_alcmt_sign_flip_gamma.png"
    )


# ============================================================
# MAIN FIGURE 5
# FINAL SIGN FLIP STRENGTH COMPARISON
# ============================================================

def plot_final_gamma_summary():

    scales = [
        0.5,
        1,
        2,
        5,
        10
    ]

    folders = [
        "0p5",
        "1p0",
        "2p0",
        "5p0",
        "10p0"
    ]

    fedavg = []
    alcmt = []

    for folder in folders:

        fedavg.append(
            macro_f1(
                f"04_sign_flip_scale/"
                f"scale_{folder}/"
                f"fedavg"
            )
        )

        alcmt.append(
            macro_f1(
                f"04_sign_flip_scale/"
                f"scale_{folder}/"
                f"robust"
            )
        )

    plt.figure(
        figsize=(8, 5.5)
    )

    plt.plot(
        scales,
        fedavg,
        marker="o",
        linewidth=2.4,
        label="FedAvg"
    )

    plt.plot(
        scales,
        alcmt,
        marker="o",
        linewidth=2.4,
        label="AL-CMT"
    )

    plt.xlabel(
        "Sign-Flip Scale (γ)"
    )

    plt.ylabel(
        "Final Macro F1"
    )

    plt.title(
        "Final Robustness against Increasing Sign-Flip Strength",
        fontweight="bold"
    )

    plt.xticks(scales)

    plt.grid(
        alpha=0.25,
        linestyle="--"
    )

    plt.legend()

    save_main(
        "fig05_final_sign_flip_summary.png"
    )


# ============================================================
# MAIN FIGURE 6
# TARGET FAMILY HEATMAP
# ============================================================

def plot_family_heatmap():

    families = [
        ("DDoS", "ddos"),
        ("DoS", "dos"),
        ("Bot", "bot"),
        ("Brute Force", "brute_force"),
        ("Infiltration", "infiltration"),
        ("Injection", "injection")
    ]

    rows = [
        (
            "FedAvg — 30%",
            "fedavg",
            30
        ),
        (
            "AL-CMT — 30%",
            "robust",
            30
        ),
        (
            "FedAvg — 50%",
            "fedavg",
            50
        ),
        (
            "AL-CMT — 50%",
            "robust",
            50
        )
    ]

    matrix = []

    for _, strategy, poison in rows:

        row = []

        for _, folder in families:

            path = (
                f"03_target_family/"
                f"{folder}/"
                f"{strategy}/"
                f"poison_{poison}"
            )

            row.append(
                target_asr(path)
            )

        matrix.append(row)

    matrix = np.array(matrix)

    plt.figure(
        figsize=(10, 5)
    )

    image = plt.imshow(
        matrix,
        aspect="auto",
        vmin=0,
        vmax=1
    )

    plt.colorbar(
        image,
        label="Target → Benign ASR"
    )

    plt.xticks(
        np.arange(len(families)),
        [x[0] for x in families],
        rotation=25,
        ha="right"
    )

    plt.yticks(
        np.arange(len(rows)),
        [x[0] for x in rows]
    )

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):

            value = matrix[row, col]

            plt.text(
                col,
                row,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=9
            )

    plt.title(
        "Targeted Label-Flipping Attack Success by Attack Family",
        fontweight="bold"
    )

    save_main(
        "fig06_target_family_heatmap.png"
    )


# ============================================================
# DETECTION HELPERS
# ============================================================

def to_bool(series):

    if series.dtype == bool:
        return series

    if np.issubdtype(
        series.dtype,
        np.number
    ):
        return series.astype(int).astype(bool)

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin([
            "true",
            "1",
            "yes"
        ])
    )


def detection_per_round(path):

    df = pd.read_csv(path)

    rcol = find_column(
        df,
        [
            "round",
            "server_round"
        ]
    )

    malicious = to_bool(
        df["is_malicious"]
    )

    flagged = to_bool(
        df["flagged"]
    )

    df = df.copy()

    df["_malicious"] = malicious
    df["_flagged"] = flagged

    rows = []

    for round_no, group in df.groupby(rcol):

        mal = group["_malicious"]
        flag = group["_flagged"]

        tp = int(
            (mal & flag).sum()
        )

        fn = int(
            (mal & ~flag).sum()
        )

        fp = int(
            (~mal & flag).sum()
        )

        tn = int(
            (~mal & ~flag).sum()
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0
        )

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0
        )

        fpr = (
            fp / (fp + tn)
            if fp + tn > 0
            else 0
        )

        rows.append({
            "round": round_no,
            "recall": recall,
            "precision": precision,
            "fpr": fpr
        })

    return pd.DataFrame(rows)


# ============================================================
# MAIN FIGURE 7
# DETECTION RECALL OVER ROUNDS — FIVE LINES
# ============================================================

def plot_detection_recall_rounds():

    scales = [
        ("γ = 0.5", "0p5"),
        ("γ = 1", "1p0"),
        ("γ = 2", "2p0"),
        ("γ = 5", "5p0"),
        ("γ = 10", "10p0")
    ]

    setup_plot(
        "AL-CMT Malicious Client Detection under Increasing Attack Strength",
        ylabel="Detection Recall"
    )

    for label, folder in scales:

        path = (
            RESULTS_ROOT
            / "04_sign_flip_scale"
            / f"scale_{folder}"
            / "robust"
            / "client_detection.csv"
        )

        data = detection_per_round(
            path
        )

        plt.plot(
            data["round"],
            data["recall"],
            linewidth=2,
            label=label
        )

    plt.ylim(
        -0.03,
        1.03
    )

    plt.legend()

    save_main(
        "fig07_detection_recall_roundwise.png"
    )


# ============================================================
# MAIN FIGURE 8
# NON-IID FEDAVG — FOUR CURVES
# ============================================================

def plot_non_iid_fedavg():

    experiments = [
        (
            "α = 0.1",
            "09_non_iid/alpha_0p1/fedavg"
        ),
        (
            "α = 0.3",
            "09_non_iid/alpha_0p3/fedavg"
        ),
        (
            "α = 0.5",
            DEFAULT_FEDAVG
        ),
        (
            "α = 1.0",
            "09_non_iid/alpha_1p0/fedavg"
        )
    ]

    plot_round_curves(
        experiments,
        "FedAvg Performance under Different Non-IID Levels",
        "fig08_non_iid_fedavg.png"
    )


# ============================================================
# MAIN FIGURE 9
# NON-IID AL-CMT — FOUR CURVES
# ============================================================

def plot_non_iid_alcmt():

    experiments = [
        (
            "α = 0.1",
            "09_non_iid/alpha_0p1/robust"
        ),
        (
            "α = 0.3",
            "09_non_iid/alpha_0p3/robust"
        ),
        (
            "α = 0.5",
            DEFAULT_ALCMT
        ),
        (
            "α = 1.0",
            "09_non_iid/alpha_1p0/robust"
        )
    ]

    plot_round_curves(
        experiments,
        "AL-CMT Performance under Different Non-IID Levels",
        "fig09_non_iid_alcmt.png"
    )


# ============================================================
# MAIN FIGURE 10
# FINAL NON-IID COMPARISON
# ============================================================

def plot_final_non_iid():

    alphas = [
        0.1,
        0.3,
        0.5,
        1.0
    ]

    fed_paths = [
        "09_non_iid/alpha_0p1/fedavg",
        "09_non_iid/alpha_0p3/fedavg",
        DEFAULT_FEDAVG,
        "09_non_iid/alpha_1p0/fedavg"
    ]

    alcmt_paths = [
        "09_non_iid/alpha_0p1/robust",
        "09_non_iid/alpha_0p3/robust",
        DEFAULT_ALCMT,
        "09_non_iid/alpha_1p0/robust"
    ]

    fedavg = [
        macro_f1(x)
        for x in fed_paths
    ]

    alcmt = [
        macro_f1(x)
        for x in alcmt_paths
    ]

    plt.figure(
        figsize=(8, 5.5)
    )

    plt.plot(
        alphas,
        fedavg,
        marker="o",
        linewidth=2.4,
        label="FedAvg"
    )

    plt.plot(
        alphas,
        alcmt,
        marker="o",
        linewidth=2.4,
        label="AL-CMT"
    )

    plt.xlabel(
        "Dirichlet α"
    )

    plt.ylabel(
        "Final Macro F1"
    )

    plt.title(
        "Impact of Statistical Heterogeneity",
        fontweight="bold"
    )

    plt.xticks(alphas)

    plt.grid(
        alpha=0.25,
        linestyle="--"
    )

    plt.legend()

    save_main(
        "fig10_final_non_iid_comparison.png"
    )


# ============================================================
# SENSITIVITY FIGURE 1
# LEARNING RATE — THREE CURVES
# ============================================================

def plot_lr_sensitivity():

    experiments = [
        (
            "LR = 0.0005",
            "05_training_hyperparams/"
            "learning_rate/lr_0p0005"
        ),
        (
            "LR = 0.001",
            DEFAULT_ALCMT
        ),
        (
            "LR = 0.002",
            "05_training_hyperparams/"
            "learning_rate/lr_0p002"
        )
    ]

    plot_round_curves(
        experiments,
        "Learning Rate Sensitivity",
        "sens01_learning_rate.png",
        save_sensitivity
    )


# ============================================================
# SENSITIVITY FIGURE 2
# LOCAL EPOCHS
# ============================================================

def plot_epoch_sensitivity():

    experiments = [
        (
            "E = 1",
            "05_training_hyperparams/"
            "local_epochs/epochs_1"
        ),
        (
            "E = 3",
            DEFAULT_ALCMT
        ),
        (
            "E = 5",
            "05_training_hyperparams/"
            "local_epochs/epochs_5"
        )
    ]

    plot_round_curves(
        experiments,
        "Local Training Epoch Sensitivity",
        "sens02_local_epochs.png",
        save_sensitivity
    )


# ============================================================
# SENSITIVITY FIGURE 3
# GRADIENT CLIPPING
# ============================================================

def plot_gradient_clip_sensitivity():

    experiments = [
        (
            "Clip = 0.5",
            "05_training_hyperparams/"
            "gradient_clip/clip_0p5"
        ),
        (
            "Clip = 1.0",
            DEFAULT_ALCMT
        ),
        (
            "Clip = 2.0",
            "05_training_hyperparams/"
            "gradient_clip/clip_2"
        )
    ]

    plot_round_curves(
        experiments,
        "Gradient Clipping Sensitivity",
        "sens03_gradient_clipping.png",
        save_sensitivity
    )


# ============================================================
# SENSITIVITY FIGURE 4
# EMA
# ============================================================

def plot_ema_sensitivity():

    experiments = [
        (
            "EMA = 0.70",
            "06_alcmt_ablation/"
            "ema/ema_0p7"
        ),
        (
            "EMA = 0.90",
            DEFAULT_ALCMT
        ),
        (
            "EMA = 0.95",
            "06_alcmt_ablation/"
            "ema/ema_0p95"
        )
    ]

    plot_round_curves(
        experiments,
        "EMA Reputation Sensitivity",
        "sens04_ema.png",
        save_sensitivity
    )


# ============================================================
# SENSITIVITY FIGURE 5
# TEMPERATURE
# ============================================================

def plot_temperature_sensitivity():

    experiments = [
        (
            "T = 0.5",
            "06_alcmt_ablation/"
            "temperature/temp_0p5"
        ),
        (
            "T = 1.0",
            "06_alcmt_ablation/"
            "temperature/temp_1"
        ),
        (
            "T = 2.0",
            DEFAULT_ALCMT
        )
    ]

    plot_round_curves(
        experiments,
        "Softmax Temperature Sensitivity",
        "sens05_temperature.png",
        save_sensitivity
    )


# ============================================================
# SENSITIVITY FIGURE 6
# NORMALIZATION — TWO CURVES
# ============================================================

def plot_normalization_roundwise():

    experiments = [
        (
            "BatchNorm",
            "05_training_hyperparams/"
            "normalization/batchnorm"
        ),
        (
            "LayerNorm",
            DEFAULT_ALCMT
        )
    ]

    plot_round_curves(
        experiments,
        "Normalization Strategy Comparison",
        "sens06_normalization.png",
        save_sensitivity
    )


# ============================================================
# SENSITIVITY FIGURE 7
# BATCH SIZE
# ============================================================

def plot_batch_roundwise():

    experiments = [
        (
            "Batch = 512",
            DEFAULT_ALCMT
        ),
        (
            "Batch = 1024",
            "05_training_hyperparams/"
            "batch_size/batch_1024"
        )
    ]

    plot_round_curves(
        experiments,
        "Batch Size Sensitivity",
        "sens07_batch_size.png",
        save_sensitivity
    )


# ============================================================
# CREATE CLEAN BASELINE TABLE
# ============================================================

def table_clean_baseline():

    configs = [
        (
            "FedAvg",
            "BatchNorm",
            "01_clean_baseline/fedavg/batchnorm"
        ),
        (
            "FedAvg",
            "LayerNorm",
            "01_clean_baseline/fedavg/layernorm"
        ),
        (
            "AL-CMT",
            "BatchNorm",
            "01_clean_baseline/robust/batchnorm"
        ),
        (
            "AL-CMT",
            "LayerNorm",
            "01_clean_baseline/robust/layernorm"
        )
    ]

    rows = []

    for method, norm, path in configs:

        data = get_final_metrics(path)

        rows.append({
            "Method": method,
            "Normalization": norm,
            "Accuracy": find_value(
                data,
                [
                    "val_accuracy",
                    "accuracy"
                ]
            ),
            "Macro Precision": find_value(
                data,
                ["macro_precision"]
            ),
            "Macro Recall": find_value(
                data,
                ["macro_recall"]
            ),
            "Macro F1": find_value(
                data,
                ["macro_f1"]
            ),
            "Weighted F1": find_value(
                data,
                ["weighted_f1"]
            ),
            "Loss": find_value(
                data,
                [
                    "loss",
                    "val_loss"
                ]
            )
        })

    pd.DataFrame(
        rows
    ).to_csv(
        TABLES / "table01_clean_baseline.csv",
        index=False
    )


# ============================================================
# FAMILY TABLE
# ============================================================

def table_clean_family():

    datasets = []

    for method, strategy in [
        ("FedAvg", "fedavg"),
        ("AL-CMT", "robust")
    ]:

        path = (
            RESULTS_ROOT
            / "01_clean_baseline"
            / strategy
            / "layernorm"
            / "family_metrics.csv"
        )

        df = pd.read_csv(path)

        rcol = find_column(
            df,
            [
                "round",
                "server_round"
            ]
        )

        df = df[
            df[rcol]
            == df[rcol].max()
        ].copy()

        df["Method"] = method

        datasets.append(df)

    df = pd.concat(
        datasets,
        ignore_index=True
    )

    df.to_csv(
        TABLES
        / "table02_clean_family_raw.csv",
        index=False
    )


# ============================================================
# SEED STABILITY TABLE
# ============================================================

def table_seed_stability():

    experiments = {

        "LF30 FedAvg": [
            DEFAULT_FEDAVG,

            "07_seed_stability/"
            "label_flip/fedavg/seed_123",

            "07_seed_stability/"
            "label_flip/fedavg/seed_2026"
        ],

        "LF30 AL-CMT": [
            DEFAULT_ALCMT,

            "07_seed_stability/"
            "label_flip/robust/seed_123",

            "07_seed_stability/"
            "label_flip/robust/seed_2026"
        ],

        "SF30 AL-CMT": [
            "02_poison_fraction/"
            "sign_flip/robust/poison_30",

            "07_seed_stability/"
            "sign_flip/robust/seed_123",

            "07_seed_stability/"
            "sign_flip/robust/seed_2026"
        ]
    }

    rows = []

    for scenario, paths in experiments.items():

        f1s = [
            macro_f1(x)
            for x in paths
        ]

        accs = [
            accuracy(x)
            for x in paths
        ]

        rows.append({
            "Scenario": scenario,

            "Macro F1 Mean":
                np.mean(f1s),

            "Macro F1 SD":
                np.std(
                    f1s,
                    ddof=1
                ),

            "Accuracy Mean":
                np.mean(accs),

            "Accuracy SD":
                np.std(
                    accs,
                    ddof=1
                )
        })

    pd.DataFrame(
        rows
    ).to_csv(
        TABLES
        / "table03_seed_stability.csv",
        index=False
    )


# ============================================================
# ABLATION TABLE
# ============================================================

def table_ablation():

    experiments = [
        (
            "Default",
            DEFAULT_ALCMT
        ),
        (
            "EMA = 0.70",
            "06_alcmt_ablation/"
            "ema/ema_0p7"
        ),
        (
            "EMA = 0.95",
            "06_alcmt_ablation/"
            "ema/ema_0p95"
        ),
        (
            "Temperature = 0.5",
            "06_alcmt_ablation/"
            "temperature/temp_0p5"
        ),
        (
            "Temperature = 1.0",
            "06_alcmt_ablation/"
            "temperature/temp_1"
        ),
        (
            "MAD threshold = -2",
            "06_alcmt_ablation/"
            "mad_threshold/mad_minus2"
        ),
        (
            "Byzantine cap = 0.5",
            "06_alcmt_ablation/"
            "byzantine_fraction/byz_0p5"
        )
    ]

    rows = []

    for name, path in experiments:

        rows.append({
            "Configuration": name,
            "Accuracy": accuracy(path),
            "Macro F1": macro_f1(path),
            "Weighted F1": weighted_f1(path)
        })

    pd.DataFrame(
        rows
    ).to_csv(
        TABLES
        / "table04_alcmt_ablation.csv",
        index=False
    )


# ============================================================
# HYPERPARAMETER TABLE
# ============================================================

def table_hyperparameters():

    configurations = [
        (
            "Learning Rate",
            "0.0005",
            "05_training_hyperparams/"
            "learning_rate/lr_0p0005"
        ),
        (
            "Learning Rate",
            "0.001",
            DEFAULT_ALCMT
        ),
        (
            "Learning Rate",
            "0.002",
            "05_training_hyperparams/"
            "learning_rate/lr_0p002"
        ),

        (
            "Local Epochs",
            "1",
            "05_training_hyperparams/"
            "local_epochs/epochs_1"
        ),
        (
            "Local Epochs",
            "3",
            DEFAULT_ALCMT
        ),
        (
            "Local Epochs",
            "5",
            "05_training_hyperparams/"
            "local_epochs/epochs_5"
        ),

        (
            "Gradient Clip",
            "0.5",
            "05_training_hyperparams/"
            "gradient_clip/clip_0p5"
        ),
        (
            "Gradient Clip",
            "1.0",
            DEFAULT_ALCMT
        ),
        (
            "Gradient Clip",
            "2.0",
            "05_training_hyperparams/"
            "gradient_clip/clip_2"
        ),

        (
            "Batch Size",
            "512",
            DEFAULT_ALCMT
        ),
        (
            "Batch Size",
            "1024",
            "05_training_hyperparams/"
            "batch_size/batch_1024"
        )
    ]

    rows = []

    for parameter, value, path in configurations:

        rows.append({
            "Parameter": parameter,
            "Value": value,
            "Accuracy": accuracy(path),
            "Macro F1": macro_f1(path),
            "Weighted F1": weighted_f1(path)
        })

    pd.DataFrame(
        rows
    ).to_csv(
        TABLES
        / "table05_training_hyperparameters.csv",
        index=False
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 80)
    print("STEP 1: COPYING SOURCE DATA")
    print("=" * 80)

    copy_plot_sources()
    copy_table_sources()

    print("\n" + "=" * 80)
    print("STEP 2: GENERATING MAIN RESEARCH FIGURES")
    print("=" * 80)

    plot_label_flip_rounds()

    plot_sign_flip_fraction_rounds()

    plot_fedavg_gamma_rounds()

    plot_alcmt_gamma_rounds()

    plot_final_gamma_summary()

    plot_family_heatmap()

    plot_detection_recall_rounds()

    plot_non_iid_fedavg()

    plot_non_iid_alcmt()

    plot_final_non_iid()

    print("\n" + "=" * 80)
    print("STEP 3: GENERATING SENSITIVITY FIGURES")
    print("=" * 80)

    plot_lr_sensitivity()

    plot_epoch_sensitivity()

    plot_gradient_clip_sensitivity()

    plot_ema_sensitivity()

    plot_temperature_sensitivity()

    plot_normalization_roundwise()

    plot_batch_roundwise()

    print("\n" + "=" * 80)
    print("STEP 4: GENERATING TABLE DATA")
    print("=" * 80)

    table_clean_baseline()

    table_clean_family()

    table_seed_stability()

    table_ablation()

    table_hyperparameters()

    print("\n" + "=" * 80)
    print("COMPLETE")
    print("=" * 80)

    print("\nSource results:")
    print(RESULTS_ROOT)

    print("\nGenerated analysis:")
    print(OUTPUT_ROOT)

    print("\nMain figures:")
    print(MAIN_PLOTS)

    print("\nSensitivity figures:")
    print(SENSITIVITY_PLOTS)

    print("\nTables:")
    print(TABLES)


if __name__ == "__main__":
    main()