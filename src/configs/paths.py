from pathlib import Path

from src.configs.config import CONFIG

PROJECT_ROOT   = Path(__file__).resolve().parents[2]

ARTIFACTS_DIR  = PROJECT_ROOT / "artifacts"
RAW_DIR        = ARTIFACTS_DIR / "raw"           # shared: one raw parquet per dataset

# Everything else is kept per dataset, e.g. artifacts/nf_ton_iot_v2/data
DATASET_DIR    = ARTIFACTS_DIR / CONFIG["data"]["dataset"]
PREPROCESSED_DIR = DATASET_DIR / "preprocessed"
DATA_DIR       = DATASET_DIR / "data"            # Non-IID .npz client partitions
MODELS_DIR     = DATASET_DIR / "models"
RESULTS_DIR    = DATASET_DIR / "results"
PLOTS_DIR      = DATASET_DIR / "plots"


def ensure_dirs() -> None:
    for d in [RAW_DIR, PREPROCESSED_DIR, DATA_DIR, MODELS_DIR, RESULTS_DIR, PLOTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
