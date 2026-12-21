"""
The one experiment runner. Each job is one federated run in its own process, so a
failure does not stop the queue. A finished job (its metrics file exists) is skipped,
so the same command can be repeated after an interruption.

    python run_experiments.py --suite baseline            # centralized reference model
    python run_experiments.py --suite clean               # every strategy, no attackers
    python run_experiments.py --suite sanity              # does each attack hurt plain averaging?
    python run_experiments.py --suite main --seeds 42 43 44
    python run_experiments.py --suite ablation --seeds 42 43 44

Options: --datasets nf_ton_iot_v2 ciciot2023   --attacks lie min_max   --ratios 0.3   --seeds 42 43

Output files in artifacts/<dataset>/results/ are named
    <kind>_<strategy>_<attack>_<NN>pct_s<seed>.csv     (or ..._clean_s<seed>.csv)
where <kind> is round_results, metrics, trust_scores or client_detection.
"""
import argparse
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = ["nf_ton_iot_v2", "ciciot2023"]
ATTACKS = ["label_flip", "sign_flip", "backdoor", "lie", "min_max", "min_sum"]

BASELINES = ["fedavg", "fedavg_uniform", "trimmed_mean", "krum", "geomed", "hra"]
OURS = ["robust", "perclass", "perclass_ae"]
ABLATIONS = ["triage", "ssfg", "ae", "full_model_cosine", "final_no_simplex", "layerwise_cosine_krum"]

MAIN_STRATEGIES = BASELINES + OURS
ALL_STRATEGIES = MAIN_STRATEGIES + ABLATIONS

# suite -> (strategies, attacks, attacker ratios). Ratio 0.0 means a clean run.
SUITES = {
    "clean":    (ALL_STRATEGIES, ["label_flip"], [0.0]),
    "main":     (MAIN_STRATEGIES, ATTACKS, [0.1, 0.3, 0.5]),
    "ablation": (["robust"] + ABLATIONS, ATTACKS, [0.3]),
}

RUN_CODE = """
from src.configs.config import CONFIG
from src.pipelines.training_pipeline import run_experiment
CONFIG["attack"].update(attack_type="{attack}", attacker_ratio={ratio})
run_experiment(results_suffix="{suffix}", strategy_name="{strategy}", seed={seed})
"""
BASELINE_CODE = "from src.pipelines.centralized_training_pipeline import run_centralized_training as r; r()"


def job(strategy: str, attack: str, ratio: float, seed: int) -> dict:
    setting = "clean" if ratio == 0 else f"{attack}_{int(ratio * 100)}pct"
    return {"strategy": strategy, "attack": attack, "ratio": ratio, "seed": seed,
            "suffix": f"_{strategy}_{setting}_s{seed}"}


def build_jobs(suite: str, seeds: list, attacks: list = None, ratios: list = None) -> list:
    if suite == "sanity":
        # Plain averaging: one clean run to compare against, then every attack at 30%.
        return [job("fedavg_uniform", "label_flip", 0.0, s) for s in seeds] + [
            job("fedavg_uniform", a, 0.3, s) for a in (attacks or ATTACKS) for s in seeds
        ]
    strategies, suite_attacks, suite_ratios = SUITES[suite]
    if suite_ratios != [0.0]:          # the clean suite has no attack to choose
        suite_attacks, suite_ratios = attacks or suite_attacks, ratios or suite_ratios
    return [job(st, a, r, s) for st in strategies for a in suite_attacks for r in suite_ratios for s in seeds]


def run(dataset: str, name: str, done_file: Path, code: str, partial_files=()) -> None:
    if done_file.exists():
        print(f"SKIP  {dataset:14s} {name} (already done)", flush=True)
        return
    for leftover in partial_files:        # rows from an interrupted run would be appended to
        leftover.unlink(missing_ok=True)
    start = time.time()
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "FL_DATASET": dataset},
        capture_output=True, text=True,
    )
    status = "OK   " if result.returncode == 0 else "FAIL "
    print(f"{status} {dataset:14s} {name}  ({(time.time() - start) / 60:.1f} min)", flush=True)
    if result.returncode != 0:
        print(result.stderr[-1500:], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FL-IDS experiment runner")
    parser.add_argument("--suite", required=True, choices=["baseline", "sanity"] + list(SUITES))
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, help="only these attacks")
    parser.add_argument("--ratios", nargs="+", type=float, help="only these attacker shares, e.g. 0.3")
    args = parser.parse_args()

    # Keep Windows awake while this script runs. No system setting is changed.
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    for dataset in args.datasets:
        results = ROOT / "artifacts" / dataset / "results"
        if args.suite == "baseline":
            run(dataset, "centralized baseline", results / "baseline_metrics.csv", BASELINE_CODE)
            continue
        for j in build_jobs(args.suite, args.seeds, args.attacks, args.ratios):
            kinds = ["round_results", "trust_scores", "client_detection"]
            run(
                dataset, j["suffix"].lstrip("_"), results / f"metrics{j['suffix']}.csv", RUN_CODE.format(**j),
                partial_files=[results / f"{kind}{j['suffix']}.csv" for kind in kinds],
            )
    print("QUEUE FINISHED", flush=True)
