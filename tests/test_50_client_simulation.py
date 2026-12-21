import argparse
import json
import os
import pickle
import random
import re
import time
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

import flwr as fl
import numpy as np
import pandas as pd
import torch
from flwr.common import ndarrays_to_parameters
from torch.utils.data import DataLoader, TensorDataset

from src.components.client.client import FLIDSClient
from src.components.model.model import MLPClassifier, get_model_parameters
from src.components.server.aggregator import RobustFLIDSStrategy
from src.configs.config import CONFIG
from src.configs.paths import DATA_DIR, PREPROCESSED_DIR, RESULTS_DIR


def parse_args():
    parser = argparse.ArgumentParser(description="Run one refined FL-IDS experiment.")
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--experiment-group", required=True)
    parser.add_argument("--experiment-path", default="")
    parser.add_argument("--output-root", default=None, help="Default: artifacts/<dataset>/results")
    parser.add_argument("--campaign-date", default=None, help="Pin all runs to one YYYY-MM-DD folder.")

    parser.add_argument("--strategy", required=True, choices=["fedavg", "robust"])
    parser.add_argument("--attack", default="none", choices=["none", "label_flip", "sign_flip"])
    parser.add_argument("--poison-fraction", type=float, default=0.0)
    parser.add_argument("--source-class", type=int, default=None)
    parser.add_argument("--target-family", default=None, help="An attack family or a class name of the current dataset")
    parser.add_argument("--target-class", type=int, default=0)
    parser.add_argument("--label-flip-rate", type=float, default=1.0)
    parser.add_argument("--sign-flip-scale", type=float, default=1.0)
    parser.add_argument("--attack-start-round", type=int, default=0)

    parser.add_argument("--normalization", default="layernorm", choices=["batchnorm", "layernorm"])
    parser.add_argument("--gradient-clip", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)

    parser.add_argument("--ema-momentum", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--mad-threshold", type=float, default=None)
    parser.add_argument("--max-byzantine-fraction", type=float, default=None)

    parser.add_argument("--num-clients", type=int, default=None)
    parser.add_argument("--clients-per-round", type=int, default=None)
    parser.add_argument("--num-rounds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default=None)

    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--gpus-per-client", type=float, default=0.25)
    parser.add_argument("--cpus-per-client", type=float, default=2.0)
    return parser.parse_args()


ARGS = parse_args()

NUM_CLIENTS = ARGS.num_clients or int(CONFIG["federated"].get("num_clients", 50))
CLIENTS_PER_ROUND = ARGS.clients_per_round or int(CONFIG["federated"].get("clients_per_round", 20))
NUM_ROUNDS = ARGS.num_rounds or int(CONFIG["federated"].get("num_rounds", 30))
INPUT_DIM = int(CONFIG["model"]["input_dim"])
NUM_CLASSES = int(CONFIG["model"]["num_classes"])
HIDDEN_DIMS = list(CONFIG["model"]["hidden_dims"])
DROPOUT_RATE = float(CONFIG["model"].get("dropout_rate", 0.2))
PARTITION_DIR = Path(ARGS.data_dir) if ARGS.data_dir else Path(DATA_DIR)


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def load_class_names() -> List[str]:
    path = Path(PREPROCESSED_DIR) / "label_encoder.pkl"
    with path.open("rb") as handle:
        encoder = pickle.load(handle)
    names = [str(x) for x in encoder.classes_]
    if len(names) != NUM_CLASSES:
        raise ValueError(
            f"label_encoder has {len(names)} classes but model expects {NUM_CLASSES}."
        )
    return names


CLASS_NAMES = load_class_names()
BENIGN_CLASS = next(
    (i for i, name in enumerate(CLASS_NAMES) if "benign" in name.lower()),
    0,
)


def family_for_label(label: str) -> str:
    x = label.lower().replace("_", " ").replace("-", " ")
    compact = re.sub(r"\s+", " ", x).strip()
    if "benign" in compact:
        return "Benign"
    if "ddos" in compact:
        return "DDoS"
    if re.search(r"(^|\s)dos(\s|$)", compact):
        return "DoS"
    if "bot" in compact:
        return "Bot"
    if "infil" in compact:
        return "Infiltration"
    if "sql" in compact or "xss" in compact or "injection" in compact:
        return "Injection"
    if "brute" in compact or "ftp" in compact or "ssh" in compact:
        return "Brute Force"
    return label        # any other class (e.g. Mirai, ransomware) is a family of its own


CLASS_FAMILIES = [family_for_label(name) for name in CLASS_NAMES]
_KNOWN_ORDER = ["Benign", "DDoS", "DoS", "Bot", "Brute Force", "Infiltration", "Injection"]
FAMILY_ORDER = [name for name in _KNOWN_ORDER if name in CLASS_FAMILIES] + [
    name for name in dict.fromkeys(CLASS_FAMILIES) if name not in _KNOWN_ORDER
]
FAMILY_TO_INDEX = {name: i for i, name in enumerate(FAMILY_ORDER)}
CLASS_TO_FAMILY_INDEX = np.asarray(
    [FAMILY_TO_INDEX[name] for name in CLASS_FAMILIES], dtype=np.int64
)


def resolve_source_classes() -> List[int]:
    if ARGS.target_family:
        # Match the family or the class name, ignoring case, spaces and underscores.
        def plain(text):
            return re.sub(r"[^a-z0-9]", "", text.lower())

        wanted = plain(ARGS.target_family)
        result = [
            i for i, (fam, name) in enumerate(zip(CLASS_FAMILIES, CLASS_NAMES))
            if wanted in (plain(fam), plain(name))
        ]
        if not result:
            raise ValueError(f"No encoded classes found for family {ARGS.target_family}")
        return result

    if ARGS.source_class is not None:
        return [int(ARGS.source_class)]

    return [int(CONFIG["attack"].get("source_class", 4))]


SOURCE_CLASSES = resolve_source_classes()
NUM_MALICIOUS_CLIENTS = int(NUM_CLIENTS * ARGS.poison_fraction)


def validate():
    if ARGS.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "GPU mode requested but CUDA is unavailable. Run: "
            "python -c \"import torch; print(torch.cuda.is_available())\""
        )
    if not 0.0 <= ARGS.poison_fraction <= 1.0:
        raise ValueError("poison_fraction must be between 0 and 1")
    if not 0.0 <= ARGS.label_flip_rate <= 1.0:
        raise ValueError("label_flip_rate must be between 0 and 1")
    if ARGS.attack == "none" and ARGS.poison_fraction != 0.0:
        raise ValueError("Clean experiments must use --poison-fraction 0")
    if ARGS.attack != "none" and NUM_MALICIOUS_CLIENTS < 1:
        raise ValueError("Attack enabled but poison fraction creates zero malicious clients")
    if not 1 <= CLIENTS_PER_ROUND <= NUM_CLIENTS:
        raise ValueError("clients_per_round must be between 1 and num_clients")

    missing = [
        PARTITION_DIR / f"client_{cid:04d}.npz"
        for cid in range(NUM_CLIENTS)
        if not (PARTITION_DIR / f"client_{cid:04d}.npz").exists()
    ]
    if missing:
        raise FileNotFoundError(f"Missing client partition: {missing[0]}")


def build_run_dir() -> Path:
    campaign_date = ARGS.campaign_date or date.today().isoformat()
    run_dir = Path(ARGS.output_root or RESULTS_DIR) / campaign_date / ARGS.experiment_group
    if ARGS.experiment_path:
        run_dir = run_dir / Path(ARGS.experiment_path)
    else:
        run_dir = run_dir / ARGS.experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


RUN_DIR = build_run_dir()


def make_model():
    return MLPClassifier(
        input_dim=INPUT_DIM,
        hidden_dims=HIDDEN_DIMS,
        num_classes=NUM_CLASSES,
        dropout_rate=DROPOUT_RATE,
        normalization=ARGS.normalization,
    )


def load_client_data(cid: int) -> Tuple[DataLoader, DataLoader, np.ndarray]:
    data = np.load(PARTITION_DIR / f"client_{cid:04d}.npz")
    if "X_train" in data.files:
        X_train = data["X_train"]
        y_train = data["y_train"]
        X_val = data["X_val"]
        y_val = data["y_val"]
    else:
        X = data["X"]
        y = data["y"]
        rng = np.random.default_rng(ARGS.seed + cid)
        idx = rng.permutation(len(X))
        val_size = int(len(X) * float(CONFIG["data"].get("val_split_ratio", 0.2)))
        val_idx, train_idx = idx[:val_size], idx[val_size:]
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
    )
    generator = torch.Generator().manual_seed(ARGS.seed + cid)
    pin = ARGS.device == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=ARGS.batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=pin,
        num_workers=0,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=ARGS.batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=pin,
        num_workers=0,
    )
    return train_loader, val_loader, y_train


def client_fn(cid: str):
    cid_int = int(cid)
    set_global_seed(ARGS.seed + cid_int)
    train_loader, val_loader, y_train = load_client_data(cid_int)
    model = make_model()
    is_poisoned = ARGS.attack != "none" and cid_int < NUM_MALICIOUS_CLIENTS

    client = FLIDSClient(
        cid=cid,
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        y_train_raw=y_train,
        config={
            "local_epochs": ARGS.local_epochs,
            "lr": ARGS.learning_rate,
            "device": ARGS.device,
            "num_classes": NUM_CLASSES,
            "is_poisoned": is_poisoned,
            "attack_type": ARGS.attack,
            "attack_start_round": ARGS.attack_start_round,
            "source_classes": SOURCE_CLASSES,
            "target_class": ARGS.target_class,
            "label_flip_rate": ARGS.label_flip_rate,
            "sign_flip_scale": ARGS.sign_flip_scale,
            "gradient_clip_norm": ARGS.gradient_clip,
            "seed": ARGS.seed,
        },
    )
    return client.to_client()


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b > 0 else 0.0


def aggregate_eval_metrics(metrics):
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for _, metric in metrics:
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                cm[i, j] += int(metric.get(f"cm_{i}_{j}", 0))

    total = int(cm.sum())
    output: Dict[str, float] = {
        "val_accuracy": safe_div(int(np.trace(cm)), total),
    }

    class_f1 = []
    class_precision = []
    class_recall = []
    supports = []

    for i in range(NUM_CLASSES):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(total - tp - fn - fp)
        support = tp + fn
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)

        output[f"class_{i}_tp"] = tp
        output[f"class_{i}_fp"] = fp
        output[f"class_{i}_fn"] = fn
        output[f"class_{i}_tn"] = tn
        output[f"class_{i}_support"] = support
        output[f"class_{i}_precision"] = precision
        output[f"class_{i}_recall"] = recall
        output[f"class_{i}_f1"] = f1

        if support > 0:
            class_precision.append(precision)
            class_recall.append(recall)
            class_f1.append(f1)
            supports.append(support)

    output["macro_precision"] = float(np.mean(class_precision)) if class_precision else 0.0
    output["macro_recall"] = float(np.mean(class_recall)) if class_recall else 0.0
    output["macro_f1"] = float(np.mean(class_f1)) if class_f1 else 0.0
    output["weighted_f1"] = (
        float(np.average(class_f1, weights=supports)) if supports and sum(supports) > 0 else 0.0
    )

    family_cm = np.zeros((len(FAMILY_ORDER), len(FAMILY_ORDER)), dtype=np.int64)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            family_cm[CLASS_TO_FAMILY_INDEX[i], CLASS_TO_FAMILY_INDEX[j]] += cm[i, j]

    family_total = int(family_cm.sum())
    for fam_idx, fam_name in enumerate(FAMILY_ORDER):
        tp = int(family_cm[fam_idx, fam_idx])
        fn = int(family_cm[fam_idx, :].sum() - tp)
        fp = int(family_cm[:, fam_idx].sum() - tp)
        tn = int(family_total - tp - fn - fp)
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)
        key = slug(fam_name)
        output[f"family_{key}_tp"] = tp
        output[f"family_{key}_fp"] = fp
        output[f"family_{key}_fn"] = fn
        output[f"family_{key}_tn"] = tn
        output[f"family_{key}_support"] = tp + fn
        output[f"family_{key}_precision"] = precision
        output[f"family_{key}_recall"] = recall
        output[f"family_{key}_f1"] = f1

    source_support = int(cm[SOURCE_CLASSES, :].sum())
    source_to_benign = int(cm[SOURCE_CLASSES, BENIGN_CLASS].sum())
    source_correct = int(sum(cm[i, i] for i in SOURCE_CLASSES))
    output["target_source_support"] = source_support
    output["target_to_benign_count"] = source_to_benign
    output["target_to_benign_asr"] = safe_div(source_to_benign, source_support)
    output["target_source_recall"] = safe_div(source_correct, source_support)
    output["target_aasr_miss_rate"] = 1.0 - output["target_source_recall"] if source_support else 0.0

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            output[f"cm_{i}_{j}"] = int(cm[i, j])

    return output


def fit_config(server_round: int):
    return {"server_round": server_round}


class TimedFedAvg(fl.server.strategy.FedAvg):
    def aggregate_fit(self, server_round, results, failures):
        start = time.perf_counter()
        parameters, metrics = super().aggregate_fit(server_round, results, failures)
        metrics = dict(metrics or {})
        metrics["aggregation_time_seconds"] = float(time.perf_counter() - start)
        return parameters, metrics


def build_strategy():
    initial_parameters = ndarrays_to_parameters(get_model_parameters(make_model()))
    common_eval = aggregate_eval_metrics

    if ARGS.strategy == "robust":
        return RobustFLIDSStrategy(
            initial_parameters=initial_parameters,
            evaluate_metrics_aggregation_fn=common_eval,
            ema_momentum=ARGS.ema_momentum,
            temperature=ARGS.temperature,
            mad_threshold=ARGS.mad_threshold,
            max_byzantine_fraction=ARGS.max_byzantine_fraction,
            local_epochs=ARGS.local_epochs,
            lr=ARGS.learning_rate,
            batch_size=ARGS.batch_size,
            clients_per_round=CLIENTS_PER_ROUND,
            telemetry_dir=str(RUN_DIR),
        )

    return TimedFedAvg(
        fraction_fit=CLIENTS_PER_ROUND / NUM_CLIENTS,
        fraction_evaluate=CLIENTS_PER_ROUND / NUM_CLIENTS,
        min_fit_clients=CLIENTS_PER_ROUND,
        min_evaluate_clients=CLIENTS_PER_ROUND,
        min_available_clients=NUM_CLIENTS,
        initial_parameters=initial_parameters,
        on_fit_config_fn=fit_config,
        evaluate_metrics_aggregation_fn=common_eval,
    )


def history_to_round_dict(history) -> Dict[int, Dict[str, float]]:
    rows: Dict[int, Dict[str, float]] = {}

    for rnd, loss in getattr(history, "losses_distributed", []):
        rows.setdefault(int(rnd), {})["loss"] = float(loss)

    for metric_name, values in getattr(history, "metrics_distributed", {}).items():
        for rnd, value in values:
            rows.setdefault(int(rnd), {})[metric_name] = value

    for metric_name, values in getattr(history, "metrics_distributed_fit", {}).items():
        for rnd, value in values:
            rows.setdefault(int(rnd), {})[f"fit_{metric_name}"] = value

    return rows


def save_results(history, total_runtime_seconds: float):
    by_round = history_to_round_dict(history)
    base_columns = {
        "experiment": ARGS.experiment_name,
        "group": ARGS.experiment_group,
        "strategy": ARGS.strategy,
        "attack": ARGS.attack,
        "poison_fraction": ARGS.poison_fraction,
        "target_family": ARGS.target_family,
        "source_classes": ",".join(map(str, SOURCE_CLASSES)),
        "target_class": ARGS.target_class,
        "label_flip_rate": ARGS.label_flip_rate,
        "sign_flip_scale": ARGS.sign_flip_scale,
        "normalization": ARGS.normalization,
        "gradient_clip": ARGS.gradient_clip,
        "learning_rate": ARGS.learning_rate,
        "local_epochs": ARGS.local_epochs,
        "batch_size": ARGS.batch_size,
        "seed": ARGS.seed,
        "num_clients": NUM_CLIENTS,
        "clients_per_round": CLIENTS_PER_ROUND,
        "num_rounds": NUM_ROUNDS,
        "device": ARGS.device,
    }

    round_rows = []
    class_rows = []
    family_rows = []
    cm_rows = []

    for rnd in sorted(by_round):
        metrics = by_round[rnd]
        round_row = dict(base_columns)
        round_row["round"] = rnd
        for key, value in metrics.items():
            if not key.startswith("class_") and not key.startswith("family_") and not key.startswith("cm_"):
                round_row[key] = value
        round_rows.append(round_row)

        for i, name in enumerate(CLASS_NAMES):
            row = {"round": rnd, "class_id": i, "class_name": name, "family": CLASS_FAMILIES[i]}
            found = False
            for field in ["tp", "fp", "fn", "tn", "support", "precision", "recall", "f1"]:
                key = f"class_{i}_{field}"
                if key in metrics:
                    row[field] = metrics[key]
                    found = True
            if found:
                class_rows.append(row)

        for fam_name in FAMILY_ORDER:
            fam_key = slug(fam_name)
            row = {"round": rnd, "family": fam_name}
            found = False
            for field in ["tp", "fp", "fn", "tn", "support", "precision", "recall", "f1"]:
                key = f"family_{fam_key}_{field}"
                if key in metrics:
                    row[field] = metrics[key]
                    found = True
            if found:
                family_rows.append(row)

        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                key = f"cm_{i}_{j}"
                if key in metrics:
                    cm_rows.append({
                        "round": rnd,
                        "true_class_id": i,
                        "true_class": CLASS_NAMES[i],
                        "pred_class_id": j,
                        "pred_class": CLASS_NAMES[j],
                        "count": metrics[key],
                    })

    pd.DataFrame(round_rows).to_csv(RUN_DIR / "rounds.csv", index=False)
    pd.DataFrame(class_rows).to_csv(RUN_DIR / "class_metrics.csv", index=False)
    pd.DataFrame(family_rows).to_csv(RUN_DIR / "family_metrics.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(RUN_DIR / "confusion_matrices.csv", index=False)

    if cm_rows:
        final_round = max(row["round"] for row in cm_rows)
        final_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        for row in cm_rows:
            if row["round"] == final_round:
                final_cm[int(row["true_class_id"]), int(row["pred_class_id"])] = int(row["count"])
        pd.DataFrame(final_cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
            RUN_DIR / "confusion_matrix_final.csv"
        )

    runtime_rows = []
    for row in round_rows:
        if "fit_aggregation_time_seconds" in row:
            runtime_rows.append({
                "round": row["round"],
                "aggregation_time_seconds": row["fit_aggregation_time_seconds"],
            })
    pd.DataFrame(runtime_rows).to_csv(RUN_DIR / "runtime.csv", index=False)

    final_metrics = by_round[max(by_round)] if by_round else {}
    aggregation_times = [
        float(row["aggregation_time_seconds"])
        for row in runtime_rows
        if "aggregation_time_seconds" in row
    ]
    summary = {
        **base_columns,
        "class_names": CLASS_NAMES,
        "class_families": CLASS_FAMILIES,
        "family_order": FAMILY_ORDER,
        "source_class_names": [CLASS_NAMES[i] for i in SOURCE_CLASSES],
        "benign_class": BENIGN_CLASS,
        "total_runtime_seconds": float(total_runtime_seconds),
        "mean_aggregation_time_seconds": float(np.mean(aggregation_times)) if aggregation_times else None,
        "std_aggregation_time_seconds": float(np.std(aggregation_times)) if aggregation_times else None,
        "gpu_name": torch.cuda.get_device_name(0) if ARGS.device == "cuda" else None,
        "final_metrics": {
            key: value
            for key, value in final_metrics.items()
            if not key.startswith("cm_")
        },
    }
    with (RUN_DIR / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=float)


def main():
    validate()
    set_global_seed(ARGS.seed)

    print("=" * 72)
    print(f"Run directory: {RUN_DIR}")
    print(f"Strategy: {ARGS.strategy} | Attack: {ARGS.attack} | poison={ARGS.poison_fraction:.0%}")
    print(f"Source classes: {[(i, CLASS_NAMES[i]) for i in SOURCE_CLASSES]}")
    print(f"Target class: {ARGS.target_class} ({CLASS_NAMES[ARGS.target_class]})")
    print(f"Device: {ARGS.device}")
    if ARGS.device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Ray GPU fraction/client: {ARGS.gpus_per_client}")
    print("=" * 72)

    strategy = build_strategy()
    start = time.perf_counter()
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
        client_resources={
            "num_cpus": ARGS.cpus_per_client,
            "num_gpus": ARGS.gpus_per_client if ARGS.device == "cuda" else 0.0,
        },
    )
    total_runtime = time.perf_counter() - start
    save_results(history, total_runtime)
    print(f"Finished in {total_runtime / 60:.2f} min")
    print(f"Saved: {RUN_DIR}")


if __name__ == "__main__":
    main()
