# evaluation_pipeline.py — turns the result files of run_experiments.py into the paper's
# summary table and plots, for the current dataset.
#
#     python -m src.pipelines.evaluation_pipeline
#
# Reads   artifacts/<dataset>/results/round_results_<strategy>_<setting>[_<tag>]_s<seed>.csv
#         and the matching client_detection_... files (our defences and HRA only).
# Writes  artifacts/<dataset>/results/summary.csv   and   artifacts/<dataset>/plots/f1_<setting>.png

import re

import matplotlib
matplotlib.use("Agg")       # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from src.configs.config import CONFIG
from src.configs.paths import RESULTS_DIR, PLOTS_DIR
from src.logging.logger import logging

PAPER_NAMES = {"robust": "final-layer cosine only", "combined_full": "DuoTrust"}   # plot labels; other strategies keep their key
LAST_ROUNDS = 5     # a run's score is the mean of its last 5 rounds: single rounds are noisy
RUN_NAME = re.compile(
    r"round_results_(?P<strategy>.+)_(?P<setting>(?:clean|(?:label_flip|sign_flip|backdoor|lie|min_max|min_sum)_\d+pct)"
    r"(?:_[a-z0-9]+)?)"          # sensitivity runs add a tag such as _alpha0p1
    r"_s(?P<seed>\d+)\.csv"
)


def load_runs() -> list:
    """One dict per finished run: its name parts, its per-round table and its detection table."""
    runs = []
    for path in sorted(RESULTS_DIR.glob("round_results_*.csv")):
        match = RUN_NAME.fullmatch(path.name)
        if not match:
            continue
        detection = path.with_name(path.name.replace("round_results_", "client_detection_"))
        metrics = path.with_name(path.name.replace("round_results_", "metrics_"))
        runs.append({
            **match.groupdict(),
            "rounds": pd.read_csv(path),
            "detection": pd.read_csv(detection) if detection.exists() else None,
            "metrics": pd.read_csv(metrics, index_col=0) if metrics.exists() else None,
        })
    return runs


def summarise() -> pd.DataFrame:
    """Mean and spread over seeds for every (strategy, setting), saved as summary.csv."""
    attack_start = CONFIG["attack"]["attack_start_round"]
    rows = []
    for run in load_runs():
        last = run["rounds"].tail(LAST_ROUNDS)

        def mean(frame, column):        # empty cells and missing columns count as "not measured"
            return pd.to_numeric(frame[column], errors="coerce").mean() if column in frame else None

        row = {
            "strategy": run["strategy"], "setting": run["setting"],
            "macro_f1": last["macro_f1"].mean(), "weighted_f1": last["weighted_f1"].mean(),
            "accuracy": last["accuracy"].mean(),
            "fpr": last["fpr"].mean(), "asr": mean(last, "asr"),
            "attacked_class_recall": mean(last, "attacked_class_recall"),
            # Under label flip this recall swings from round to round, so the last 5 rounds can
            # look good or bad by luck: also report the mean over every round from the attack start.
            "attacked_class_recall_attack_rounds": mean(
                run["rounds"][run["rounds"]["round"] >= attack_start], "attacked_class_recall"),
            "aggregation_seconds": mean(run["rounds"], "aggregation_seconds"),      # over all rounds
            "precision": None, "recall": None,
            "attackers": 0, "attackers_caught": 0, "honest": 0, "honest_caught": 0,
        }
        if run["metrics"] is not None:        # macro precision and recall of the final model
            row.update(precision=run["metrics"].loc["macro avg", "precision"],
                       recall=run["metrics"].loc["macro avg", "recall"])
        if run["detection"] is not None:
            d = run["detection"][run["detection"]["round"] >= attack_start]
            bad, good = d[d["is_malicious"] == 1], d[d["is_malicious"] == 0]
            row.update(attackers=len(bad), attackers_caught=bad["flagged"].sum(),
                       honest=len(good), honest_caught=good["flagged"].sum())
        rows.append(row)

    columns = ["strategy", "setting", "seeds", "macro_f1", "macro_f1_std", "accuracy", "precision", "recall",
               "weighted_f1", "fpr", "attacked_class_recall", "attacked_class_recall_attack_rounds", "asr",
               "attackers_flagged", "honest_flagged",
               "aggregation_seconds"]
    if not rows:
        return pd.DataFrame(columns=columns)

    measured = ["macro_f1", "accuracy", "precision", "recall", "weighted_f1", "fpr", "attacked_class_recall",
                "attacked_class_recall_attack_rounds", "asr", "aggregation_seconds"]
    frame = pd.DataFrame(rows).astype({name: float for name in measured})
    groups = frame.groupby(["strategy", "setting"])
    table = groups[measured].mean()
    table["macro_f1_std"] = groups["macro_f1"].std()
    table["seeds"] = groups.size()
    counts = groups[["attackers", "attackers_caught", "honest", "honest_caught"]].sum()
    table["attackers_flagged"] = counts["attackers_caught"] / counts["attackers"]     # empty when nothing was logged
    table["honest_flagged"] = counts["honest_caught"] / counts["honest"]

    table = table.reset_index()[columns].sort_values(["setting", "macro_f1"], ascending=[True, False])
    table.to_csv(RESULTS_DIR / "summary.csv", index=False)
    return table


def plot_f1_curves() -> None:
    """One plot per setting: macro F1 per round, one line per strategy (mean over seeds)."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    curves = {}
    for run in load_runs():
        curves.setdefault(run["setting"], {}).setdefault(run["strategy"], []).append(
            run["rounds"].set_index("round")["macro_f1"]
        )
    for setting, strategies in curves.items():
        plt.figure(figsize=(10, 5))
        for strategy, seeds in sorted(strategies.items()):
            pd.concat(seeds, axis=1).mean(axis=1).plot(label=PAPER_NAMES.get(strategy, strategy))
        if setting != "clean":
            plt.axvline(CONFIG["attack"]["attack_start_round"], color="grey", linestyle="--", label="attack starts")
        plt.xlabel("Round")
        plt.ylabel("Macro F1 (test set)")
        plt.title(f"{CONFIG['data']['dataset']}: {setting}")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"f1_{setting}.png", dpi=150)
        plt.close()


def run_evaluation() -> None:
    table = summarise()
    plot_f1_curves()
    print(table.round(4).to_string(index=False))
    logging.info(f"[Eval] {len(table)} rows written to {RESULTS_DIR / 'summary.csv'}; plots in {PLOTS_DIR}")


if __name__ == "__main__":
    run_evaluation()
