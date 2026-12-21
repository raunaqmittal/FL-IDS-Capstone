"""
Attack sanity check: does each attack hurt an undefended model?

Runs fedavg_uniform with 30% attackers for every attack, plus one clean run to
compare against, on both datasets. An attack that does not lower macro F1 is not
worth defending against. Finished jobs are skipped, so the script can be restarted.

    python run_attack_sanity.py
"""
import ctypes
import os

from run_baselines import DATASETS, ROOT, run

# trust_then_strike is left out: with trust_rounds=5 and attacks starting at round 11
# it does exactly the same as min_max.
ATTACKS = ["label_flip", "sign_flip", "backdoor", "lie", "min_max", "min_sum"]

CODE = """
from src.configs.config import CONFIG
from src.pipelines.training_pipeline import run_experiment
CONFIG["attack"].update(attack_type="{attack}", attacker_ratio={ratio})
run_experiment(results_suffix="{suffix}", strategy_name="fedavg_uniform")
"""

if __name__ == "__main__":
    # Keep Windows awake while this script runs. No system setting is changed.
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    for dataset in DATASETS:
        models = ROOT / "artifacts" / dataset / "models"
        jobs = [("clean", "label_flip", 0.0)] + [(a, a, 0.3) for a in ATTACKS]
        for name, attack, ratio in jobs:
            suffix = f"_sanity_{name}"
            run(
                dataset, f"sanity: {name}", models / f"fl_global_model{suffix}.pth",
                CODE.format(attack=attack, ratio=ratio, suffix=suffix),
            )
    print("QUEUE FINISHED", flush=True)
