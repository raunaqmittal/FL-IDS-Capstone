"""
The one experiment runner. Each job is one federated run in its own process, so a
failure does not stop the queue. A finished job (its metrics file exists) is skipped,
so the same command can be repeated after an interruption.

    python run_experiments.py --suite baseline            # centralized reference model
    python run_experiments.py --suite clean               # every strategy, no attackers
    python run_experiments.py --suite sanity              # does each attack hurt plain averaging?
    python run_experiments.py --suite main --seeds 42 43 44
    python run_experiments.py --suite ablation --seeds 42 43 44
    python run_experiments.py --suite sensitivity --studies alpha defence

Options: --datasets nf_ton_iot_v2 ciciot2023   --attacks lie min_max   --ratios 0.3   --seeds 42 43
         --workers 3     run three experiments at the same time (same results, less waiting)

Output files in artifacts/<dataset>/results/ are named
    <kind>_<strategy>_<attack>_<NN>pct_s<seed>.csv     (or ..._clean_s<seed>.csv)
where <kind> is round_results, metrics, trust_scores or client_detection.
Sensitivity runs add a tag for the setting they change, e.g. ..._30pct_alpha0p1_s42.csv.
"""
import argparse
import ctypes
import json
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = ["nf_ton_iot_v2", "ciciot2023"]
# min_sum is not run: it is a weaker form of min_max and had no effect in the sanity check.
ATTACKS = ["label_flip", "sign_flip", "backdoor", "lie", "min_max"]

BASELINES = ["fedavg", "fedavg_uniform", "trimmed_mean", "krum", "geomed", "hra", "lfighter"]
OURS = ["robust", "perclass", "perclass_ae", "flippair", "combined", "combined_full"]
ABLATIONS = ["triage", "ssfg", "ae", "full_model_cosine", "final_no_simplex", "layerwise_cosine_krum"]

MAIN_STRATEGIES = BASELINES + OURS
ALL_STRATEGIES = MAIN_STRATEGIES + ABLATIONS

# suite -> (strategies, attacks, attacker ratios). Ratio 0.0 means a clean run.
SUITES = {
    "clean":    (ALL_STRATEGIES, ["label_flip"], [0.0]),
    "main":     (MAIN_STRATEGIES, ATTACKS, [0.1, 0.3, 0.5]),
    "ablation": (["robust"] + ABLATIONS, ATTACKS, [0.3]),
}

# Sensitivity studies: change ONE setting at a time, at 30% attackers.
SENSITIVITY_STRATEGIES = ["fedavg_uniform", "combined_full"]
ALPHAS = [0.1, 0.3, 1.0]                 # how non-IID the client split is (default 0.5)
DEFENCE_SETTINGS = {                     # config key: (short tag, values to try); defaults 0.9, 2.0, -3.0
    "ema_momentum": ("ema", [0.5, 0.8, 0.95]),
    "temperature": ("temp", [0.5, 1.0, 5.0]),
    "mad_threshold": ("mad", [-2.0, -4.0]),
}
FLIP_RATES = [0.25, 0.5, 0.75]           # share of the source class an attacker relabels (default 1.0)
SIGN_SCALES = [0.5, 2.0, 5.0, 10.0]      # size of the sign-flipped update (default 1.0)
TRAINING_OPTIONS = {                     # tag: settings changed (defaults: LayerNorm, no gradient clipping)
    "batchnorm": {"model": {"normalization": "batchnorm"}},
    "gradclip1.0": {"federated": {"gradient_clip_norm": 1.0}},
    "batchnormgradclip1.0": {"model": {"normalization": "batchnorm"}, "federated": {"gradient_clip_norm": 1.0}},
}
STUDIES = ["alpha", "defence", "flip_rate", "flip_class", "sign_scale", "training"]

RUN_CODE = """
from src.configs.config import CONFIG
from src.pipelines.training_pipeline import run_experiment
CONFIG["attack"].update(attack_type="{attack}", attacker_ratio={ratio})
for section, values in {overrides!r}.items():
    CONFIG[section].update(values)
run_experiment(results_suffix="{suffix}", strategy_name="{strategy}", seed={seed})
"""
BASELINE_CODE = "from src.pipelines.centralized_training_pipeline import run_centralized_training as r; r()"


def job(strategy: str, attack: str, ratio: float, seed: int, tag: str = "", overrides: dict = None,
        study: str = None, alpha: float = None) -> dict:
    setting = "clean" if ratio == 0 else f"{attack}_{int(ratio * 100)}pct"
    if tag:
        setting += "_" + tag.replace(".", "p").replace("-", "m")     # alpha 0.1 -> alpha0p1, mad -2.0 -> madm2p0
    return {"strategy": strategy, "attack": attack, "ratio": ratio, "seed": seed, "study": study,
            "alpha": alpha, "overrides": overrides or {}, "suffix": f"_{strategy}_{setting}_s{seed}"}


def sensitivity_jobs(seeds: list, classes: list, attack: str = "label_flip") -> list:
    """One job per (study value, strategy, seed). `attack` is used by the alpha, defence and training studies."""
    defences = [s for s in SENSITIVITY_STRATEGIES if s != "fedavg_uniform"]
    attack_classes = [i for i, name in enumerate(classes) if "benign" not in name.lower()]
    jobs = []
    for seed in seeds:
        for strategy in SENSITIVITY_STRATEGIES:
            for alpha in ALPHAS:
                jobs.append(job(strategy, attack, 0.3, seed, f"alpha{alpha}", study="alpha", alpha=alpha))
            for rate in FLIP_RATES:
                jobs.append(job(strategy, "label_flip", 0.3, seed, f"fliprate{rate}",
                                {"attack": {"label_flip_rate": rate}}, "flip_rate"))
            for index in attack_classes:        # which attack class is relabelled as benign
                jobs.append(job(strategy, "label_flip", 0.3, seed, f"flipclass{index}",
                                {"attack": {"source_class": index}}, "flip_class"))
            for scale in SIGN_SCALES:
                jobs.append(job(strategy, "sign_flip", 0.3, seed, f"signscale{scale}",
                                {"attack": {"sign_flip_scale": scale}}, "sign_scale"))
            for tag, overrides in TRAINING_OPTIONS.items():
                jobs.append(job(strategy, attack, 0.3, seed, tag, overrides, "training"))
        for strategy in defences:               # plain averaging has no defence settings
            for key, (short, values) in DEFENCE_SETTINGS.items():
                for value in values:
                    jobs.append(job(strategy, attack, 0.3, seed, f"{short}{value}", {"defense": {key: value}}, "defence"))
    return jobs


def build_jobs(suite: str, seeds: list, attacks: list = None, ratios: list = None, classes: list = None) -> list:
    if suite == "sensitivity":
        return sensitivity_jobs(seeds, classes, (attacks or ["label_flip"])[0])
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


def run_all(tasks: list, workers: int = 1) -> None:
    """
    Run every task (the arguments of run()). With workers > 1 that many experiments run
    at the same time. Each one is still its own process with its own files, so the
    results are the same as running them one by one.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda task: run(*task), tasks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FL-IDS experiment runner")
    parser.add_argument("--suite", required=True, choices=["baseline", "sanity", "sensitivity"] + list(SUITES))
    parser.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES, help="sensitivity suite only")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, help="only these attacks")
    parser.add_argument("--ratios", nargs="+", type=float, help="only these attacker shares, e.g. 0.3")
    parser.add_argument("--workers", type=int, default=1, help="how many experiments to run at the same time")
    args = parser.parse_args()

    # Keep Windows awake while this script runs. No system setting is changed.
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    tasks = []
    for dataset in args.datasets:
        results = ROOT / "artifacts" / dataset / "results"
        if args.suite == "baseline":
            tasks.append((dataset, "centralized baseline", results / "baseline_metrics.csv", BASELINE_CODE))
            continue

        classes = json.loads((ROOT / "artifacts" / dataset / "preprocessed" / "meta.json").read_text())["classes"]
        jobs = build_jobs(args.suite, args.seeds, args.attacks, args.ratios, classes)
        if args.suite == "sensitivity":
            jobs = [j for j in jobs if j["study"] in args.studies]

        # The alpha study needs its own client splits: built once from the current shards, then reused.
        sweeps = ROOT / "artifacts" / dataset / "data_sweeps"
        alphas = sorted({j["alpha"] for j in jobs if j["alpha"] is not None})
        if alphas:
            subprocess.run(
                [sys.executable, "prepare_non_iid_partitions.py", "--alphas", *map(str, alphas)],
                cwd=ROOT, env={**os.environ, "FL_DATASET": dataset}, check=True, capture_output=True,
            )

        for j in jobs:
            if j["alpha"] is not None:
                folder = sweeps / ("alpha_" + str(j["alpha"]).replace(".", "p"))
                j["overrides"] = {"data": {"partition_dir": str(folder)}}
            kinds = ["round_results", "trust_scores", "client_detection"]
            tasks.append((
                dataset, j["suffix"].lstrip("_"), results / f"metrics{j['suffix']}.csv", RUN_CODE.format(**j),
                [results / f"{kind}{j['suffix']}.csv" for kind in kinds],
            ))

    run_all(tasks, args.workers)
    print("QUEUE FINISHED", flush=True)
