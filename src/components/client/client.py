import sys
from typing import Any, Dict, List, Optional, Tuple

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from src.logging.logger import logging
from src.exception.exception import FLIDSException
from src.components.model.model import (
    MLPClassifier,
    get_model_parameters,
    set_model_parameters,
)
from src.components.client.attacker import (
    inject_backdoor_trigger,
    scale_gradient_to_norm,
)


def class_weights(y: np.ndarray, num_classes: int, cap: float) -> np.ndarray:
    """Balanced class weights, capped. Classes a client does not have keep weight 1."""
    weights = np.ones(num_classes, dtype=np.float32)
    present = np.unique(y)
    if len(present) > 0:
        weights[present] = compute_class_weight(
            class_weight="balanced",
            classes=present,
            y=y,
        )
    return np.clip(weights, a_min=None, a_max=cap)


class FLIDSClient(fl.client.NumPyClient):
    """
    Flower client for one IoT gateway: local training, single-client attacks
    (label flip, sign flip, backdoor) and class-wise evaluation.

    Min-Max, Min-Sum, LIE and trust-then-strike need several attackers' updates,
    so they are applied in training_pipeline.apply_colluding_attack().
    """

    def __init__(
        self,
        cid: str,
        train_loader: DataLoader,
        val_loader: DataLoader,
        model: MLPClassifier,
        config: Optional[Dict[str, Any]] = None,
        X_train_raw: Optional[np.ndarray] = None,
        y_train_raw: Optional[np.ndarray] = None,
    ):
        self.cid = str(cid)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model = model
        self.config = config or {}
        self.X_train_raw = X_train_raw
        self.y_train_raw = y_train_raw

        requested_device = str(
            self.config.get(
                "device",
                "cuda" if torch.cuda.is_available() else "cpu",
            )
        ).lower()
        if requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
        self.device = torch.device(requested_device)
        self.model.to(self.device)

        self.local_epochs = int(self.config.get("local_epochs", 1))
        self.lr = float(self.config.get("lr", 1e-3))
        self.weight_decay = float(self.config.get("weight_decay", 0.0))
        self.is_poisoned = bool(self.config.get("is_poisoned", False))
        self.weight_cap = float(self.config.get("weight_cap", 10.0))
        self.num_classes = int(self.config.get("num_classes", 15))
        self.gradient_clip_norm = self.config.get("gradient_clip_norm", None)
        self.seed = int(self.config.get("seed", 42))

    def get_parameters(self, config) -> List[np.ndarray]:
        return get_model_parameters(self.model)

    def _flip_labels(
        self,
        labels: torch.Tensor,
        source_classes: List[int],
        target_class: int,
        flip_rate: float,
        rng: np.random.Generator,
    ) -> Tuple[torch.Tensor, int, int]:
        y_np = labels.detach().cpu().numpy().copy()
        source_mask = np.isin(y_np, np.asarray(source_classes, dtype=np.int64))
        source_seen = int(source_mask.sum())
        if source_seen == 0:
            return labels, 0, 0

        if flip_rate >= 1.0:
            flip_mask = source_mask
        elif flip_rate <= 0.0:
            flip_mask = np.zeros_like(source_mask, dtype=bool)
        else:
            flip_mask = source_mask & (rng.random(len(y_np)) < flip_rate)

        flipped = int(flip_mask.sum())
        y_np[flip_mask] = target_class
        return (
            torch.tensor(y_np, dtype=torch.long, device=self.device),
            flipped,
            source_seen,
        )

    def fit(
        self,
        parameters: List[np.ndarray],
        config,
    ) -> Tuple[List[np.ndarray], int, Dict[str, float]]:
        try:
            set_model_parameters(self.model, parameters)
            global_parameters = [np.array(layer, copy=True) for layer in parameters]

            server_round = int(config.get("server_round", 0))
            attack_start = int(self.config.get("attack_start_round", 0))
            attack_type = str(self.config.get("attack_type", "none")).lower()
            attack_active = (
                self.is_poisoned
                and server_round >= attack_start
                and attack_type != "none"
            )

            source_classes = self.config.get("source_classes", None)
            if source_classes is None:
                source_classes = [int(self.config.get("source_class", 1))]
            source_classes = [int(x) for x in source_classes]
            target_class = int(self.config.get("target_class", 0))
            label_flip_rate = float(self.config.get("label_flip_rate", 1.0))

            cid_int = int(self.cid) if self.cid.isdigit() else 0
            rng = np.random.default_rng(
                self.seed + 100_003 * cid_int + 1_009 * server_round
            )

            active_loader = self.train_loader
            if attack_active and attack_type in ("backdoor", "both"):
                if self.X_train_raw is not None and self.y_train_raw is not None:
                    trigger_idx = self.config.get("trigger_feature_idx", [0, 5])
                    trigger_vals = self.config.get("trigger_values", [999999, 1])
                    inject_ratio = float(self.config.get("inject_ratio", 0.1))
                    X_poisoned, y_poisoned = inject_backdoor_trigger(
                        self.X_train_raw,
                        self.y_train_raw,
                        trigger_idx,
                        trigger_vals,
                        inject_ratio,
                        target_class,
                    )
                    poisoned_dataset = TensorDataset(
                        torch.tensor(X_poisoned, dtype=torch.float32),
                        torch.tensor(y_poisoned, dtype=torch.long),
                    )
                    active_loader = DataLoader(
                        poisoned_dataset,
                        batch_size=self.train_loader.batch_size or 64,
                        shuffle=True,
                        drop_last=True,
                        pin_memory=(self.device.type == "cuda"),
                    )
                else:
                    logging.warning(
                        f"[Client {self.cid}] Backdoor requested but raw arrays were not provided."
                    )

            self.model.train()
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
            )

            if self.y_train_raw is not None:
                y_for_weights = self.y_train_raw
            else:
                label_batches = [
                    y_batch.detach().cpu().numpy()
                    for _, y_batch in active_loader
                ]
                y_for_weights = (
                    np.concatenate(label_batches)
                    if label_batches
                    else np.array([], dtype=np.int64)
                )

            capped_weights = class_weights(y_for_weights, self.num_classes, self.weight_cap)
            weight_tensor = torch.tensor(
                capped_weights,
                dtype=torch.float32,
                device=self.device,
            )
            loss_fn = nn.CrossEntropyLoss(weight=weight_tensor)

            total_loss = 0.0
            total_examples = 0
            correct = 0
            labels_flipped = 0
            source_labels_seen = 0

            for _ in range(self.local_epochs):
                for x, y in active_loader:
                    x = x.to(self.device, non_blocking=True).float()
                    y = y.to(self.device, non_blocking=True).long()

                    if attack_active and attack_type in ("label_flip", "both"):
                        y, flipped, seen = self._flip_labels(
                            y,
                            source_classes,
                            target_class,
                            label_flip_rate,
                            rng,
                        )
                        labels_flipped += flipped
                        source_labels_seen += seen

                    optimizer.zero_grad(set_to_none=True)
                    logits = self.model(x)
                    loss = loss_fn(logits, y)
                    loss.backward()

                    if self.gradient_clip_norm is not None:
                        clip_norm = float(self.gradient_clip_norm)
                        if clip_norm > 0:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(),
                                max_norm=clip_norm,
                            )

                    optimizer.step()

                    batch_size = y.size(0)
                    total_loss += loss.item() * batch_size
                    total_examples += batch_size
                    predictions = torch.argmax(logits, dim=1)
                    correct += (predictions == y).sum().item()

            avg_loss = total_loss / max(total_examples, 1)
            train_accuracy = correct / max(total_examples, 1)
            params = get_model_parameters(self.model)

            if attack_active and attack_type == "sign_flip":
                sign_flip_scale = float(self.config.get("sign_flip_scale", 1.0))
                malicious_parameters = []
                for local_layer, global_layer in zip(params, global_parameters):
                    local_update = local_layer - global_layer
                    malicious_update = -sign_flip_scale * local_update
                    malicious_layer = global_layer + malicious_update
                    malicious_parameters.append(
                        malicious_layer.astype(local_layer.dtype, copy=False)
                    )
                params = malicious_parameters

            if attack_active and attack_type in ("backdoor", "both"):
                if bool(self.config.get("scale_to_benign_norm", False)):
                    # The attacker hides by matching the size of the global model it received.
                    target_norm = float(
                        np.linalg.norm(np.concatenate([g.flatten() for g in global_parameters]))
                    )
                    params = scale_gradient_to_norm(params, target_norm)

            metrics = {
                "train_loss": float(avg_loss),
                "train_accuracy": float(train_accuracy),
                "cid": float(cid_int),
                "is_poisoned": float(self.is_poisoned),
                "attack_active": float(attack_active),
                "labels_flipped": float(labels_flipped),
                "source_labels_seen": float(source_labels_seen),
            }
            return params, total_examples, metrics

        except Exception as error:
            raise FLIDSException(error, sys)

    def evaluate(
        self,
        parameters: List[np.ndarray],
        config,
    ) -> Tuple[float, int, Dict[str, float]]:
        try:
            set_model_parameters(self.model, parameters)
            self.model.eval()
            loss_fn = nn.CrossEntropyLoss()

            total_loss = 0.0
            total_examples = 0
            confusion = np.zeros(
                (self.num_classes, self.num_classes),
                dtype=np.int64,
            )

            with torch.no_grad():
                for x, y in self.val_loader:
                    x = x.to(self.device, non_blocking=True).float()
                    y = y.to(self.device, non_blocking=True).long()
                    logits = self.model(x)
                    loss = loss_fn(logits, y)
                    predictions = torch.argmax(logits, dim=1)

                    batch_size = y.size(0)
                    total_loss += loss.item() * batch_size
                    total_examples += batch_size

                    y_np = y.detach().cpu().numpy().astype(np.int64)
                    pred_np = predictions.detach().cpu().numpy().astype(np.int64)
                    np.add.at(confusion, (y_np, pred_np), 1)

            avg_loss = total_loss / max(total_examples, 1)
            correct = int(np.trace(confusion))
            accuracy = correct / max(total_examples, 1)
            cid_int = int(self.cid) if self.cid.isdigit() else -1

            metrics: Dict[str, float] = {
                "val_accuracy": float(accuracy),
                "cid": float(cid_int),
            }
            for true_idx in range(self.num_classes):
                for pred_idx in range(self.num_classes):
                    metrics[f"cm_{true_idx}_{pred_idx}"] = int(
                        confusion[true_idx, pred_idx]
                    )

            return float(avg_loss), total_examples, metrics

        except Exception as error:
            raise FLIDSException(error, sys)
