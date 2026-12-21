"""
Unattended baseline queue for both datasets:
  1. centralized baseline (reference score, with a per-class metrics table)
  2. one clean federated run (no attackers) for every strategy

Each job runs in its own process, so one failure does not stop the queue.
Finished jobs are skipped, so the script can be restarted safely.

    python run_baselines.py
"""
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = ["nf_ton_iot_v2", "ciciot2023"]
STRATEGIES = [
    "fedavg", "fedavg_uniform", "trimmed_mean", "krum", "geomed",
    "layerwise_cosine_krum", "hra", "robust", "ssfg", "triage",
]


def run(dataset: str, name: str, done_file: Path, code: str) -> None:
    if done_file.exists():
        print(f"SKIP  {dataset:14s} {name} (already done)", flush=True)
        return
    start = time.time()
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "FL_DATASET": dataset},
        capture_output=True,
        text=True,
    )
    status = "OK   " if result.returncode == 0 else "FAIL "
    print(f"{status} {dataset:14s} {name}  ({(time.time() - start) / 60:.1f} min)", flush=True)
    if result.returncode != 0:
        print(result.stderr[-1500:], flush=True)


if __name__ == "__main__":
    # Keep Windows awake while this script runs. No system setting is changed.
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    for dataset in DATASETS:
        results = ROOT / "artifacts" / dataset / "results"
        run(
            dataset, "centralized baseline", results / "baseline_metrics.csv",
            "from src.pipelines.centralized_training_pipeline import run_centralized_training as r; r()",
        )
        for strategy in STRATEGIES:
            suffix = f"_clean_{strategy}"
            run(
                dataset, f"clean FL: {strategy}", ROOT / "artifacts" / dataset / "models" / f"fl_global_model{suffix}.pth",
                f"from src.pipelines.training_pipeline import run_experiment as r; r(results_suffix='{suffix}', strategy_name='{strategy}')",
            )
    print("QUEUE FINISHED", flush=True)
