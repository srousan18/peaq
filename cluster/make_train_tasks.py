"""Write the rebuttal training queues for cluster/run_queue.sbatch.

Every run uses train_keeper_DD.py unchanged apart from env overrides: 1e7 steps,
NUM_ENVS=4, the v4 curriculum and Optuna PPO hyperparameters, checkpoints at
1M/3M/5M. Outputs land in runs/<group>/<task_id>/ (model.zip, model_<step>.zip, logs/).

  T0   control: submitted configuration retrained on cluster hardware
  T1   each step-reward coefficient scaled by 0.8 / 1.2, one at a time
  T1b  terminal peak weight and trace-gate exponent scaled by 0.8 / 1.2
  T2   W in {10, 40} at K=4; K in {0, 2, 8} at W=20
  T3   feature ablations as in the paper (board columns zeroed), at the 1e7 budget
  T3s  strict ablations: board columns plus their global-context summaries
  T5   (--t5, separate queue train_t5) trace features/reward on the intended |Tr(D)|/2^n
       scale (FIX_TRACE=1); all other runs keep the submitted 2^-n-scaled trace

Run from the repo root with the project venv (imports the env for reward defaults):
  python cluster/make_train_tasks.py
  python cluster/make_train_tasks.py --seeds 1525 2024 7777
  python cluster/make_train_tasks.py --t5      # only writes cluster/tasks/train_t5.tsv
"""
import argparse
import json
import os
import shlex
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from identity_keeper_env import DEFAULT_REWARD_WEIGHTS  # noqa: E402

SEEDS = [1525, 2024, 7777, 314, 9999]
STEP_COEFS = ["w_peak", "w_growth", "w_shrink", "w_trace", "step_cost"]
EXTRA_COEFS = ["terminal_peak", "trace_gate"]
FACTORS = [0.8, 1.2]
CHECKPOINTS = "1000000 3000000 5000000"

# Board columns 7-9 are peeks, 10-13 cross-frontier matching. Global 9-10 summarise
# matching and 11-12 summarise peeks; the paper's ablations zeroed board columns only.
ABLATIONS = {
    "no_col8": ({8}, {11}),
    "no_peek": ({7, 8, 9}, {11, 12}),
    "no_match": ({10, 11, 12, 13}, {9, 10}),
    "no_peek_match": (set(range(7, 14)), {9, 10, 11, 12}),
}
# 8.1 h for 3M steps on the laptop (throughput collapse); kept out of the node-filling queue.
LONG_ABLATIONS = {"no_peek_match"}


def command(group, task_id, seed, total_steps, **env):
    out = f"runs/{group}/{task_id}"
    env = {"SEED": seed, "TOTAL_TIMESTEPS": total_steps, "NUM_ENVS": 4, "RUN_NAME": "model",
           "OUT_DIR": out, "LOG_DIR": f"{out}/logs", "CHECKPOINT_STEPS": CHECKPOINTS, **env}
    assigns = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())
    return f"{assigns} python -u train_keeper_DD.py"


def scaled(name, factor):
    return {name: round(DEFAULT_REWARD_WEIGHTS[name] * factor, 6)}


def cols(values):
    return " ".join(str(v) for v in sorted(values))


def build(seeds, total_steps):
    slow, normal, long_ = [], [], []  # slow first so they start early when slots are short
    for s in seeds:
        normal.append((f"T0_control_s{s}", command("T0", f"T0_control_s{s}", s, total_steps)))
        for name in STEP_COEFS:
            for f in FACTORS:
                tid = f"T1_{name}_x{f}_s{s}"
                normal.append((tid, command("T1", tid, s, total_steps,
                                            REWARD_WEIGHTS=json.dumps(scaled(name, f)))))
        for name in EXTRA_COEFS:
            for f in FACTORS:
                tid = f"T1b_{name}_x{f}_s{s}"
                normal.append((tid, command("T1b", tid, s, total_steps,
                                            REWARD_WEIGHTS=json.dumps(scaled(name, f)))))
        for w, k in [(10, 4), (40, 4), (20, 0), (20, 2), (20, 8)]:
            tid = f"T2_W{w}_K{k}_s{s}"
            task = (tid, command("T2", tid, s, total_steps, MAX_SLOTS=w, MAX_PEEK=k))
            (slow if (k == 8 or w == 40) else normal).append(task)
        for name, (board, glob) in ABLATIONS.items():
            for group, extra in [("T3", {}), ("T3s", {"DISABLED_GLOBALS": cols(glob)})]:
                tid = f"{group}_{name}_s{s}"
                task = (tid, command(group, tid, s, total_steps, DISABLED_COLS=cols(board), **extra))
                if name in LONG_ABLATIONS:
                    long_.append(task)
                elif "peek" in name:
                    slow.append(task)
                else:
                    normal.append(task)
    return slow + normal, long_


def write(path, tasks):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for tid, cmd in tasks:
            f.write(f"{tid}\t{cmd}\n")
    print(f"{path}: {len(tasks)} tasks")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--steps", type=int, default=10_000_000)
    p.add_argument("--t5", action="store_true", help="only write the trace-fix queue train_t5.tsv")
    args = p.parse_args()

    tasks_dir = os.path.join(REPO, "cluster", "tasks")
    if args.t5:
        write(os.path.join(tasks_dir, "train_t5.tsv"),
              [(f"T5_fixtrace_s{s}", command("T5", f"T5_fixtrace_s{s}", s, args.steps, FIX_TRACE=1))
               for s in args.seeds])
        return
    train, long_ = build(args.seeds, args.steps)
    write(os.path.join(tasks_dir, "train.tsv"), train)
    write(os.path.join(tasks_dir, "train_long.tsv"), long_)
    # Two short runs that exercise every override; check them before the real queues.
    smoke = [("smoke_default", command("smoke", "smoke_default", 1525, 16384)),
             ("smoke_overrides", command("smoke", "smoke_overrides", 1525, 16384, MAX_SLOTS=40,
                                         MAX_PEEK=8, DISABLED_COLS="7 8 9", DISABLED_GLOBALS="11 12",
                                         REWARD_WEIGHTS=json.dumps(scaled("w_peak", 0.8))))]
    write(os.path.join(tasks_dir, "smoke.tsv"), smoke)


if __name__ == "__main__":
    main()
