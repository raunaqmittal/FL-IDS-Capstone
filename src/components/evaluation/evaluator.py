import csv
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score, classification_report

from src.configs.paths import RESULTS_DIR


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, attacked_class: int = None) -> dict:
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

    cm = confusion_matrix(y_true, y_pred)
    n_classes = cm.shape[0]
    fprs = []
    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - cm[c, :].sum() - cm[:, c].sum() + tp
        fpr_c = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fprs.append(fpr_c)
    macro_fpr = float(np.mean(fprs))

    metrics = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "fpr": macro_fpr,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm,
    }
    if attacked_class is not None:
        # Share of the attacked class's rows that are still recognised. A label flip can
        # collapse this while macro F1 barely moves.
        rows = y_true == attacked_class
        metrics["attacked_class_recall"] = float((y_pred[rows] == attacked_class).mean()) if rows.any() else 0.0
    return metrics


def save_metrics_table(y_true, y_pred, class_names: list, path) -> pd.DataFrame:
    """
    Save precision, recall, F1 and row count for every class, plus overall accuracy and
    macro / weighted averages, as a CSV table. "macro avg" recall is the balanced accuracy.
    """
    report = classification_report(
        y_true, y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    accuracy = report.pop("accuracy")
    table = pd.DataFrame(report).T
    table.loc["accuracy"] = [None, None, accuracy, len(y_true)]
    table = table.loc[class_names + ["accuracy", "macro avg", "weighted avg"]]
    table.to_csv(path)
    return table


def compute_asr(model, trigger_loader, benign_class_idx: int = 0) -> float:
    import torch
    model.eval()
    total = 0
    classified_benign = 0

    with torch.no_grad():
        for x, _ in trigger_loader:
            logits = model(x.float())
            preds = torch.argmax(logits, dim=1)
            classified_benign += (preds == benign_class_idx).sum().item()
            total += len(preds)

    return classified_benign / total if total > 0 else 0.0


def backdoor_success_rate(model, X: np.ndarray, y: np.ndarray, attack_cfg: dict) -> float:
    """
    Stamp the backdoor trigger on every test row that is not the target (benign) class
    and return the share the model then calls benign. X itself is not changed.
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    target = attack_cfg["target_class"]
    X_trigger = X[y != target].copy()
    X_trigger[:, attack_cfg["trigger_feature_idx"]] = attack_cfg["trigger_values"]
    rows = TensorDataset(torch.tensor(X_trigger), torch.zeros(len(X_trigger)))
    return compute_asr(model, DataLoader(rows, batch_size=8192), target)


def log_round_results(server_round: int, metrics: dict, filename: str = "round_results.csv") -> None:
    path = RESULTS_DIR / filename
    file_exists = path.exists()

    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["round", "accuracy", "macro_f1", "weighted_f1", "fpr",
                             "attacked_class_recall", "aggregation_seconds", "asr"])
        writer.writerow([
            server_round,
            round(metrics.get("accuracy", 0), 6),
            round(metrics.get("macro_f1", 0), 6),
            round(metrics.get("weighted_f1", 0), 6),
            round(metrics.get("fpr", 0), 6),
            round(metrics["attacked_class_recall"], 6) if "attacked_class_recall" in metrics else "",
            round(metrics["aggregation_seconds"], 6) if "aggregation_seconds" in metrics else "",
            round(metrics["asr"], 6) if "asr" in metrics else "",   # backdoor runs only
        ])


def log_trust_scores(server_round: int, trust_scores: dict, filename: str = "trust_scores.csv") -> None:
    path = RESULTS_DIR / filename
    file_exists = path.exists()

    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["round", "client_id", "trust_score"])
        for cid, score in trust_scores.items():
            writer.writerow([server_round, cid, round(float(score), 6)])


def log_client_detection(server_round: int, client_ids, malicious_ids: set, flagged, weights,
                         filename: str = "client_detection.csv") -> None:
    """One row per sampled client: was it malicious, was it flagged, and its weight in the average."""
    path = RESULTS_DIR / filename
    file_exists = path.exists()

    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["round", "client_id", "is_malicious", "flagged", "weight"])
        for cid, is_flagged, weight in zip(client_ids, flagged, weights):
            writer.writerow([server_round, cid, int(cid in malicious_ids), int(is_flagged), round(float(weight), 6)])
