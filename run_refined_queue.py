import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional


from src.configs.config import CONFIG
from src.configs.paths import DATASET_DIR, PREPROCESSED_DIR, RESULTS_DIR

PROJECT_ROOT = Path(__file__).resolve().parent
RUNNER = PROJECT_ROOT / "tests" / "test_50_client_simulation.py"
OUTPUT_ROOT = RESULTS_DIR            # artifacts/<dataset>/results


def attack_classes() -> List[str]:
    """Every class of the current dataset except benign, as --target-family values."""
    import json
    classes = json.loads((PREPROCESSED_DIR / "meta.json").read_text())["classes"]
    return [c for c in classes if "benign" not in c.lower()]


@dataclass
class Experiment:
    group: str
    path: str
    name: str
    strategy: str
    attack: str = "none"
    poison_fraction: float = 0.0
    extra: Dict[str, object] = field(default_factory=dict)


def base_extra():
    return {
        "normalization": "layernorm",
        "learning-rate": 0.001,
        "local-epochs": 3,
        "batch-size": 512,
        "num-rounds": 30,
        "seed": 42,
    }


def merged(**kwargs):
    d = base_extra()
    d.update(kwargs)
    return d


def build_experiments() -> List[Experiment]:
    exps: List[Experiment] = []

    # 01 — Clean baseline: 4
    for strategy in ["fedavg", "robust"]:
        for norm in ["batchnorm", "layernorm"]:
            exps.append(Experiment(
                group="01_clean_baseline",
                path=f"{strategy}/{norm}",
                name=f"clean_{strategy}_{norm}",
                strategy=strategy,
                extra=merged(normalization=norm),
            ))

    # 02 — Poison severity: 12
    # 10/30/50% keeps the sweep compact while still giving low/moderate/severe points.
    for attack in ["label_flip", "sign_flip"]:
        for poison in [0.10, 0.30, 0.50]:
            for strategy in ["fedavg", "robust"]:
                exps.append(Experiment(
                    group="02_poison_fraction",
                    path=f"{attack}/{strategy}/poison_{int(poison*100):02d}",
                    name=f"{attack}_{strategy}_p{int(poison*100):02d}",
                    strategy=strategy,
                    attack=attack,
                    poison_fraction=poison,
                    extra=merged(),
                ))

    # 03 — Target attack family: 24
    # Moderate/severe poisoning; each family is relabelled to Benign.
    families = attack_classes()
    for family in families:
        for poison in [0.30, 0.50]:
            for strategy in ["fedavg", "robust"]:
                exps.append(Experiment(
                    group="03_target_family",
                    path=f"{family}/{strategy}/poison_{int(poison*100):02d}",
                    name=f"lf_{family}_{strategy}_p{int(poison*100):02d}",
                    strategy=strategy,
                    attack="label_flip",
                    poison_fraction=poison,
                    extra=merged(**{"target-family": family, "label-flip-rate": 1.0}),
                ))

    # 04 — Sign-flip strength: 10
    for scale in [0.5, 1.0, 2.0, 5.0, 10.0]:
        for strategy in ["fedavg", "robust"]:
            scale_tag = str(scale).replace(".", "p")
            exps.append(Experiment(
                group="04_sign_flip_scale",
                path=f"scale_{scale_tag}/{strategy}",
                name=f"signflip_scale_{scale_tag}_{strategy}",
                strategy=strategy,
                attack="sign_flip",
                poison_fraction=0.30,
                extra=merged(**{"sign-flip-scale": scale}),
            ))

    # 05 — Training hyperparameter sensitivity: 8
    # Reference configuration is 02_poison_fraction/label_flip/robust/poison_30.
    hyper = [
        ("learning_rate/lr_0p0005", {"learning-rate": 0.0005}),
        ("learning_rate/lr_0p002", {"learning-rate": 0.002}),
        ("local_epochs/epochs_1", {"local-epochs": 1}),
        ("local_epochs/epochs_5", {"local-epochs": 5}),
        ("gradient_clip/clip_0p5", {"gradient-clip": 0.5}),
        ("gradient_clip/clip_2", {"gradient-clip": 2.0}),
        ("batch_size/batch_1024", {"batch-size": 1024}),
        ("normalization/batchnorm", {"normalization": "batchnorm"}),
    ]
    for path, overrides in hyper:
        tag = path.replace("/", "_")
        exps.append(Experiment(
            group="05_training_hyperparams",
            path=path,
            name=f"lf30_alcmt_{tag}",
            strategy="robust",
            attack="label_flip",
            poison_fraction=0.30,
            extra=merged(**overrides),
        ))

    # 06 — AL-CMT ablation/sensitivity: 6
    # Reference values come from config/default run and are not repeated here.
    ablations = [
        ("ema/ema_0p7", {"ema-momentum": 0.7}),
        ("ema/ema_0p95", {"ema-momentum": 0.95}),
        ("temperature/temp_0p5", {"temperature": 0.5}),
        ("temperature/temp_1", {"temperature": 1.0}),
        ("mad_threshold/mad_minus2", {"mad-threshold": -2.0}),
        ("byzantine_fraction/byz_0p5", {"max-byzantine-fraction": 0.5}),
    ]
    for path, overrides in ablations:
        tag = path.replace("/", "_")
        exps.append(Experiment(
            group="06_alcmt_ablation",
            path=path,
            name=f"lf30_alcmt_{tag}",
            strategy="robust",
            attack="label_flip",
            poison_fraction=0.30,
            extra=merged(**overrides),
        ))

    # 07 — Seed stability: 6
    # seed=42 is already present in group 02; these add seeds 123 and 2026.
    headline = [
        ("label_flip", "fedavg"),
        ("label_flip", "robust"),
        ("sign_flip", "robust"),
    ]
    for attack, strategy in headline:
        for seed in [123, 2026]:
            exps.append(Experiment(
                group="07_seed_stability",
                path=f"{attack}/{strategy}/seed_{seed}",
                name=f"{attack}_{strategy}_p30_seed{seed}",
                strategy=strategy,
                attack=attack,
                poison_fraction=0.30,
                extra=merged(seed=seed),
            ))

    # 08 — Runtime/client-scaling: 4
    # Shorter 10-round clean runs; same machine/GPU for a fair overhead comparison.
    for clients_per_round in [10, 20]:
        for strategy in ["fedavg", "robust"]:
            exps.append(Experiment(
                group="08_runtime",
                path=f"client_scaling/clients_{clients_per_round}/{strategy}",
                name=f"runtime_clients{clients_per_round}_{strategy}",
                strategy=strategy,
                extra=merged(**{
                    "clients-per-round": clients_per_round,
                    "num-rounds": 10,
                }),
            ))

    # 09 — Non-IID sensitivity: 6
    # alpha=0.5 is the normal reference; these are the non-default alpha values.
    for alpha in [0.1, 0.3, 1.0]:
        alpha_tag = str(alpha).replace(".", "p")
        data_dir = str(DATASET_DIR / "data_sweeps" / f"alpha_{alpha_tag}")
        for strategy in ["fedavg", "robust"]:
            exps.append(Experiment(
                group="09_non_iid",
                path=f"alpha_{alpha_tag}/{strategy}",
                name=f"noniid_alpha_{alpha_tag}_{strategy}_lf30",
                strategy=strategy,
                attack="label_flip",
                poison_fraction=0.30,
                extra=merged(**{"data-dir": data_dir}),
            ))

    return exps


def parse_args():
    p = argparse.ArgumentParser(description="Run the structured 80-experiment FL-IDS campaign.")
    p.add_argument("--groups", nargs="*", default=None,
                   help="Only run these group names, e.g. 02_poison_fraction 03_target_family")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--gpu-fraction", type=float, default=0.25)
    p.add_argument("--cpus-per-client", type=float, default=2.0)
    p.add_argument("--campaign-date", default=date.today().isoformat())
    return p.parse_args()


def add_flag(cmd: List[str], key: str, value):
    if value is None:
        return
    cmd.extend([f"--{key}", str(value)])


def command_for(exp: Experiment, args) -> List[str]:
    cmd = [
        sys.executable,
        str(RUNNER),
        "--experiment-name", exp.name,
        "--experiment-group", exp.group,
        "--experiment-path", exp.path,
        "--campaign-date", args.campaign_date,
        "--strategy", exp.strategy,
        "--attack", exp.attack,
        "--poison-fraction", str(exp.poison_fraction),
        "--device", "cuda",
        "--gpus-per-client", str(args.gpu_fraction),
        "--cpus-per-client", str(args.cpus_per_client),
    ]
    for key, value in exp.extra.items():
        add_flag(cmd, key, value)
    return cmd


def run_dir(exp: Experiment, campaign_date: str) -> Path:
    return OUTPUT_ROOT / campaign_date / exp.group / Path(exp.path)


def main():
    args = parse_args()
    experiments = build_experiments()
    if args.groups:
        wanted = set(args.groups)
        experiments = [e for e in experiments if e.group in wanted]
    if args.limit is not None:
        experiments = experiments[:args.limit]

    print(f"Campaign date: {args.campaign_date}")
    print(f"Experiments selected: {len(experiments)}")
    print(f"GPU fraction/client: {args.gpu_fraction}")

    passed = 0
    failed = 0
    skipped = 0
    campaign_start = time.perf_counter()

    for index, exp in enumerate(experiments, start=1):
        directory = run_dir(exp, args.campaign_date)
        summary = directory / "summary.json"
        log_file = directory / "run.log"

        if summary.exists() and not args.force:
            skipped += 1
            print(f"[{index}/{len(experiments)}] SKIP {exp.name}")
            continue

        cmd = command_for(exp, args)
        print(f"[{index}/{len(experiments)}] RUN  {exp.name}")
        print(" ".join(cmd))
        if args.dry_run:
            continue

        directory.mkdir(parents=True, exist_ok=True)
        with log_file.open("w", encoding="utf-8") as handle:
            env = os.environ.copy()
            existing_pythonpath = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                str(PROJECT_ROOT)
                if not existing_pythonpath
                else str(PROJECT_ROOT) + os.pathsep + existing_pythonpath
            )

            process = subprocess.Popen(
                cmd,
                cwd=PROJECT_ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="")
                handle.write(line)
            return_code = process.wait()

        if return_code == 0:
            passed += 1
        else:
            failed += 1
            print(f"FAILED ({return_code}): {exp.name}")

        # Free stale Ray workers/VRAM before the next simulation.
        subprocess.run(
            ["ray", "stop", "--force"],
            check=False,
            cwd=PROJECT_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(3)

    elapsed = time.perf_counter() - campaign_start
    print("=" * 72)
    print(f"Done. passed={passed}, failed={failed}, skipped={skipped}")
    print(f"Campaign wall time: {elapsed/3600:.2f} h")
    print("=" * 72)


if __name__ == "__main__":
    main()
