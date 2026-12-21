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
