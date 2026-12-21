import json
import os
from pathlib import Path
import yaml

CONFIG_YAML = Path(__file__).resolve().parent / "config.yaml"

with open(CONFIG_YAML, "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

# Pick the dataset in config.yaml, or per run with the FL_DATASET environment variable.
CONFIG["data"]["dataset"] = os.environ.get("FL_DATASET", CONFIG["data"]["dataset"])


def apply_meta(config: dict, meta: dict) -> None:
    """Model size and attack classes depend on the dataset, so they come from its meta.json."""
    config["model"]["input_dim"] = meta["input_dim"]
    config["model"]["num_classes"] = meta["num_classes"]
    config["attack"]["source_class"] = meta["source_class"]
    config["attack"]["target_class"] = meta["target_class"]


# The backdoor trigger is chosen per dataset.
_dataset = CONFIG["datasets"][CONFIG["data"]["dataset"]]
CONFIG["attack"]["trigger_feature_idx"] = _dataset["trigger_feature_idx"]
CONFIG["attack"]["trigger_values"] = _dataset["trigger_values"]

_meta = CONFIG_YAML.parents[2] / "artifacts" / CONFIG["data"]["dataset"] / "preprocessed" / "meta.json"
if _meta.exists():
    apply_meta(CONFIG, json.loads(_meta.read_text()))
