import pandas as pd

from src.pipelines import evaluation_pipeline as ep


def _write_run(folder, name, f1, flagged_attackers):
    rounds = pd.DataFrame({"round": range(1, 21), "accuracy": 0.9, "macro_f1": f1, "weighted_f1": 0.9, "fpr": 0.01,
                           "attacked_class_recall": f1 / 2, "aggregation_seconds": 0.02, "asr": ""})
    rounds.loc[rounds["round"].between(11, 15), "attacked_class_recall"] = 0.0     # a collapse early in the attack
    rounds.to_csv(folder / f"round_results_{name}.csv", index=False)
    # Round 12: clients 0-3 are malicious, `flagged_attackers` of them are flagged; honest client 4 is flagged too.
    rows = [(12, c, int(c < 4), int(c < flagged_attackers or c == 4), 0.1) for c in range(10)]
    pd.DataFrame(rows, columns=["round", "client_id", "is_malicious", "flagged", "weight"]).to_csv(
        folder / f"client_detection_{name}.csv", index=False)
    # Per-class table of the final model, as save_metrics_table() writes it.
    pd.DataFrame(
        {"precision": [0.9, 0.5, None, 0.7, 0.8], "recall": [0.8, 0.4, None, 0.6, 0.7],
         "f1-score": [0.85, 0.45, 0.75, 0.65, 0.76], "support": [80, 20, 100, 100, 100]},
        index=["Benign", "ddos", "accuracy", "macro avg", "weighted avg"],
    ).to_csv(folder / f"metrics_{name}.csv")


def test_summary_averages_seeds_and_reports_detection(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "RESULTS_DIR", tmp_path)
    _write_run(tmp_path, "fedavg_uniform_label_flip_30pct_s1", f1=0.50, flagged_attackers=2)
    _write_run(tmp_path, "fedavg_uniform_label_flip_30pct_s2", f1=0.60, flagged_attackers=4)
    _write_run(tmp_path, "perclass_ae_clean_s1", f1=0.70, flagged_attackers=0)

    table = ep.summarise().set_index(["strategy", "setting"])

    row = table.loc[("fedavg_uniform", "label_flip_30pct")]
    assert row["seeds"] == 2
    assert round(row["macro_f1"], 4) == 0.55
    assert (row["precision"], row["recall"]) == (0.7, 0.6)     # macro averages of the final model
    assert row["weighted_f1"] == 0.9
    assert round(row["attacked_class_recall"], 4) == 0.275     # last 5 rounds: mean of 0.25 and 0.30
    # rounds 11-20: five rounds at 0 and five at the normal value, so half of 0.275
    assert round(row["attacked_class_recall_attack_rounds"], 4) == 0.1375
    assert round(row["aggregation_seconds"], 4) == 0.02
    assert round(row["attackers_flagged"], 4) == 0.75        # (2 + 4) of 8 attackers
    assert round(row["honest_flagged"], 4) == round(1 / 6, 4)
    assert table.loc[("perclass_ae", "clean"), "seeds"] == 1
    assert (tmp_path / "summary.csv").exists()


def test_sensitivity_runs_are_summarised_as_their_own_setting(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "RESULTS_DIR", tmp_path)
    _write_run(tmp_path, "robust_label_flip_30pct_s1", f1=0.50, flagged_attackers=2)
    _write_run(tmp_path, "robust_label_flip_30pct_alpha0p1_s1", f1=0.40, flagged_attackers=2)

    table = ep.summarise().set_index(["strategy", "setting"])
    assert round(table.loc[("robust", "label_flip_30pct"), "macro_f1"], 4) == 0.5
    assert round(table.loc[("robust", "label_flip_30pct_alpha0p1"), "macro_f1"], 4) == 0.4
