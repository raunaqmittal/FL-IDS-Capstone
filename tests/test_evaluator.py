import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.components.evaluation import evaluator
from src.components.model.model import MLPClassifier


def test_compute_metrics_values():
    m = evaluator.compute_metrics(np.array([0, 0, 1, 1, 2, 2]), np.array([0, 0, 1, 0, 2, 2]))
    assert abs(m["accuracy"] - 5 / 6) < 1e-5
    assert 0 < m["macro_f1"] < 1
    assert 0 < m["fpr"] < 1
    assert m["confusion_matrix"].shape == (3, 3)


def test_compute_metrics_perfect_prediction_has_zero_fpr():
    m = evaluator.compute_metrics(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]))
    assert m["fpr"] == 0.0


def test_compute_asr_is_a_fraction():
    loader = DataLoader(TensorDataset(torch.randn(20, 44), torch.ones(20, dtype=torch.long)), batch_size=8)
    asr = evaluator.compute_asr(MLPClassifier(44, [256, 128, 64], 15), loader, benign_class_idx=0)
    assert 0.0 <= asr <= 1.0


def test_csv_loggers_write_header_and_rows(tmp_path, monkeypatch):
    # Write into a temp folder so real result files are never touched.
    monkeypatch.setattr(evaluator, "RESULTS_DIR", tmp_path)

    row = {"accuracy": 0.99, "macro_f1": 0.55, "weighted_f1": 0.98, "fpr": 0.01}
    evaluator.log_round_results(1, row, filename="rounds.csv")
    evaluator.log_round_results(2, row, filename="rounds.csv")
    lines = (tmp_path / "rounds.csv").read_text().strip().split("\n")
    assert lines[0].startswith("round")
    assert len(lines) == 3

    evaluator.log_trust_scores(1, {"0": 0.5, "1": 0.3, "2": -0.8}, filename="trust.csv")
    assert len((tmp_path / "trust.csv").read_text().strip().split("\n")) == 4


def test_metrics_table_has_per_class_rows_and_overall_rows(tmp_path):
    import pandas as pd

    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 1])     # class 0: 3 of 4 found; class 1: both found, 1 false alarm
    path = tmp_path / "metrics.csv"

    evaluator.save_metrics_table(y_true, y_pred, ["Benign", "ddos"], path)

    t = pd.read_csv(path, index_col=0)
    assert list(t.index) == ["Benign", "ddos", "accuracy", "macro avg", "weighted avg"]
    assert t.loc["Benign", ["precision", "recall", "support"]].tolist() == [1.0, 0.75, 4]
    assert t.loc["ddos", "recall"] == 1.0
    assert round(t.loc["ddos", "precision"], 4) == 0.6667
    assert round(t.loc["accuracy", "f1-score"], 4) == 0.8333
    assert round(t.loc["macro avg", "recall"], 4) == 0.875


def test_round_results_include_backdoor_success_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluator, "RESULTS_DIR", tmp_path)
    row = {"accuracy": 0.9, "macro_f1": 0.5, "weighted_f1": 0.9, "fpr": 0.01, "asr": 0.25,
           "attacked_class_recall": 0.4, "aggregation_seconds": 0.0123}
    evaluator.log_round_results(1, row, filename="rounds.csv")
    header, line = (tmp_path / "rounds.csv").read_text().strip().split("\n")
    assert header.split(",")[-3:] == ["attacked_class_recall", "aggregation_seconds", "asr"]
    assert line.split(",")[-3:] == ["0.4", "0.0123", "0.25"]


def test_recall_of_one_class_from_the_predictions():
    y_true = np.array([0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 0, 0, 0])      # 1 of the 4 rows of class 1 is found
    assert evaluator.compute_metrics(y_true, y_pred, attacked_class=1)["attacked_class_recall"] == 0.25


def test_client_detection_log_has_one_row_per_client(tmp_path, monkeypatch):
    import pandas as pd
    monkeypatch.setattr(evaluator, "RESULTS_DIR", tmp_path)

    evaluator.log_client_detection(
        11, client_ids=[7, 3, 9], malicious_ids={3}, flagged=np.array([False, True, False]),
        weights=np.array([0.5, 0.0, 0.5]), filename="detection.csv",
    )

    t = pd.read_csv(tmp_path / "detection.csv")
    assert list(t.columns) == ["round", "client_id", "is_malicious", "flagged", "weight"]
    assert t["client_id"].tolist() == [7, 3, 9]
    assert t["is_malicious"].tolist() == [0, 1, 0]
    assert t["flagged"].tolist() == [0, 1, 0]
    assert t["weight"].tolist() == [0.5, 0.0, 0.5]


class _TriggerModel(torch.nn.Module):
    """Predicts class 0 (benign) when feature 0 carries the trigger value, class 1 otherwise."""
    def forward(self, x):
        benign = (x[:, 0] > 5).float()
        return torch.stack([benign, 1 - benign], dim=1)


def test_backdoor_success_rate_counts_triggered_attack_rows_called_benign():
    X = np.zeros((10, 4), dtype=np.float32)
    y = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    attack = {"trigger_feature_idx": [0], "trigger_values": [9.0], "target_class": 0}

    assert evaluator.backdoor_success_rate(_TriggerModel(), X, y, attack) == 1.0
    attack["trigger_values"] = [1.0]          # a trigger the model does not react to
    assert evaluator.backdoor_success_rate(_TriggerModel(), X, y, attack) == 0.0
    assert X.sum() == 0                       # the real test rows are not modified
