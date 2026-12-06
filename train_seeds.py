"""
train_seeds.py
==============
Runs train_keeper_DD.py sequentially for 4 remaining seeds.
Seed 1525 is already done (ppo_identity_keeper.zip).

Each model saved as:  ppo_identity_keeper_v4_general_s{SEED}.zip
Logs written to:      logs_v4_general_s{SEED}/

Run:
    .venv/bin/python train_seeds.py
"""

import os
import subprocess
import sys
import time

SEEDS = [2024, 7777, 314, 9999]

PYTHON = sys.executable   # uses whichever python launched this script

def run_seed(seed: int):
    env = os.environ.copy()
    env["SEED"] = str(seed)
    # inherit all other settings (TRAIN_SPECIALTY, TOTAL_TIMESTEPS, NUM_ENVS, etc.)

    print(f"\n{'='*60}")
    print(f"  Starting seed={seed}")
    print(f"  Model will be saved as: ppo_identity_keeper_v4_general_s{seed}.zip")
    print(f"{'='*60}\n")

    t0 = time.time()
    result = subprocess.run(
        [PYTHON, "train_keeper_DD.py"],
        env=env,
    )
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"\n[WARN] seed={seed} exited with code {result.returncode} after {elapsed/3600:.2f}h")
    else:
        print(f"\n[OK]   seed={seed} finished in {elapsed/3600:.2f}h")

    return result.returncode


if __name__ == "__main__":
    print(f"Training {len(SEEDS)} seeds sequentially: {SEEDS}")
    print(f"Seed 1525 already done → ppo_identity_keeper.zip\n")

    failures = []
    for seed in SEEDS:
        code = run_seed(seed)
        if code != 0:
            failures.append(seed)

    print(f"\n{'='*60}")
    print(f"All seeds done.")
    if failures:
        print(f"  Failed seeds (non-zero exit): {failures}")
    else:
        print(f"  All completed successfully.")
    print(f"{'='*60}")
