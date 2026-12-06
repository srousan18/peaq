"""
Hyperparameter Optimization for IdentityKeeperEnv using Optuna.

Each trial trains MaskablePPO for TRIAL_TIMESTEPS (default 1M) on the
general curriculum, then evaluates on a fixed validation set of 30 circuits.
A MedianPruner checks every EVAL_FREQ steps and stops clearly bad trials early.
Results are stored in SQLite so the study survives interruptions and resumes.

Tuned hyperparameters
---------------------
  learning_rate  — log-uniform [1e-5, 5e-4]
  gamma          — uniform [0.95, 0.9999]
  ent_coef       — log-uniform [1e-4, 0.05]
  n_steps        — categorical {1024, 2048, 4096, 8192}
  batch_size     — categorical {64, 128, 256, 512}
  gae_lambda     — uniform [0.90, 0.99]
  n_epochs       — categorical {5, 10, 20}
  clip_range     — uniform [0.10, 0.40]
  net_arch       — categorical {[128,128], [256,256], [256,128], [512,256]}

Run
---
    .venv/bin/python hpo_optuna.py                      # 30 trials
    N_TRIALS=50 .venv/bin/python hpo_optuna.py          # 50 trials
    TRIAL_TIMESTEPS=500000 .venv/bin/python hpo_optuna.py  # fast proxy

Resume after interruption — just run the same command again; the SQLite
storage loads the existing study automatically.
"""

import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["QISKIT_PARALLEL"] = "FALSE"
os.environ["RAYON_RS_NUM_CPUS"] = "1"

import numpy as np
import gymnasium as gym
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from identity_keeper_env import IdentityKeeperEnv
from dynamic_circuits import DynamicCircuitGenerator

# ── Constants ──────────────────────────────────────────────────────────────────

TRAIN_DIFFICULTY = 3
TRAIN_SPECIALTY  = "general"
NUM_ENVS         = int(os.getenv("NUM_ENVS", "4"))
TRIAL_TIMESTEPS  = int(os.getenv("TRIAL_TIMESTEPS", "1000000"))
N_TRIALS         = int(os.getenv("N_TRIALS", "30"))
EVAL_FREQ        = int(os.getenv("EVAL_FREQ", "200000"))  # steps between pruning evals
N_VAL_CIRCUITS   = 30
STUDY_NAME       = os.getenv("STUDY_NAME", "qcec_rl_hpo")
STORAGE          = f"sqlite:///{STUDY_NAME}.db"

NET_ARCH_MAP = {
    "128x2":   [128, 128],
    "256x2":   [256, 256],   # current default
    "256-128": [256, 128],
    "512-256": [512, 256],
}

# ── Fixed validation circuits (generated once, reused every trial) ─────────────

_VAL_CIRCUITS: list | None = None


def get_val_circuits() -> list:
    global _VAL_CIRCUITS
    if _VAL_CIRCUITS is None:
        gen = DynamicCircuitGenerator(
            min_qubits=4, max_qubits=14, min_depth=5, max_depth=20,
            difficulty=TRAIN_DIFFICULTY, specialty=TRAIN_SPECIALTY,
        )
        rng = np.random.default_rng(42)
        _VAL_CIRCUITS = [gen.generate() for _ in range(N_VAL_CIRCUITS)]
        print(f"[HPO] Generated {N_VAL_CIRCUITS} fixed validation circuits (seed=42).")
    return _VAL_CIRCUITS


# ── Environment helpers ────────────────────────────────────────────────────────

class DynamicEnvWrapper(gym.Wrapper):
    def __init__(self, env, generator):
        super().__init__(env)
        self.generator = generator

    def set_curriculum(self, difficulty, max_qubits):
        self.generator.set_curriculum(difficulty=difficulty, max_qubits=max_qubits)

    def reset(self, **kwargs):
        qc_g, qc_gp = self.generator.generate()
        self.env.unwrapped.qc_g_template = qc_g
        self.env.unwrapped.qc_gp_template = qc_gp
        return self.env.reset(**kwargs)

    def action_masks(self):
        return self.env.action_masks()


def _mask_fn(env):
    return env.action_masks()


def make_train_env(rank: int, log_dir: str):
    def _init():
        gen = DynamicCircuitGenerator(
            min_qubits=4, max_qubits=6, min_depth=5, max_depth=15,
            difficulty=TRAIN_DIFFICULTY, specialty=TRAIN_SPECIALTY,
        )
        dummy_qc, _ = gen.generate()
        env = IdentityKeeperEnv(dummy_qc, dummy_qc, max_action_slots=20,
                                max_steps=500, auto_ff=False)
        env = DynamicEnvWrapper(env, gen)
        env = ActionMasker(env, _mask_fn)
        env = Monitor(env, filename=os.path.join(log_dir, f"monitor_{rank}.csv"))
        env.reset(seed=42 + rank)
        return env
    return _init


# ── Validation evaluation ──────────────────────────────────────────────────────

def evaluate_model(model: MaskablePPO, circuits: list) -> float:
    """Run model on fixed validation circuits; return mean episode reward."""
    rewards = []
    for qc1, qc2 in circuits:
        env = IdentityKeeperEnv(qc1, qc2, max_action_slots=20,
                                max_steps=500, auto_ff=False)
        env = ActionMasker(env, lambda e: e.action_masks())
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0
        while not done:
            masks = env.action_masks()
            action, _ = model.predict(obs, action_masks=masks, deterministic=True)
            obs, r, term, trunc, _ = env.step(action)
            ep_reward += r
            done = term or trunc
        rewards.append(ep_reward)
        env.close()
    return float(np.mean(rewards))


# ── Optuna + Curriculum callback ───────────────────────────────────────────────

class HPOCallback(BaseCallback):
    """Combines curriculum advancement with Optuna pruning checks."""

    PHASES = [
        (3_500_000, 8, 20),
        (3_000_000, 7, 18),
        (2_500_000, 6, 16),
        (2_000_000, 5, 14),
        (1_500_000, 4, 12),
        (1_000_000, 3, 10),
        (500_000,   2,  8),
        (1,         1,  6),
    ]

    def __init__(self, trial: optuna.Trial, val_circuits: list,
                 eval_freq: int, verbose: int = 0):
        super().__init__(verbose)
        self.trial       = trial
        self.val_circuits = val_circuits
        self.eval_freq   = eval_freq
        self.eval_idx    = 0
        self.last_eval_t = 0
        self.curr_phase  = 0

    def _on_step(self) -> bool:
        # ── Curriculum ──────────────────────────────────────────────────────
        for threshold, phase_id, max_q in self.PHASES:
            if self.num_timesteps >= threshold and self.curr_phase < phase_id:
                self.training_env.env_method(
                    "set_curriculum", difficulty=TRAIN_DIFFICULTY, max_qubits=max_q
                )
                self.curr_phase = phase_id
                break

        # ── Pruning check ───────────────────────────────────────────────────
        if self.num_timesteps - self.last_eval_t >= self.eval_freq:
            mean_r = evaluate_model(self.model, self.val_circuits)
            self.trial.report(mean_r, self.eval_idx)
            self.eval_idx   += 1
            self.last_eval_t = self.num_timesteps
            if self.verbose:
                print(f"  [trial {self.trial.number}] step={self.num_timesteps} "
                      f"val_reward={mean_r:.2f}")
            if self.trial.should_prune():
                raise optuna.TrialPruned()

        return True


# ── Objective ──────────────────────────────────────────────────────────────────

def objective(trial: optuna.Trial) -> float:
    # Sample hyperparameters
    lr          = trial.suggest_float("learning_rate", 1e-5, 5e-4, log=True)
    gamma       = trial.suggest_float("gamma", 0.95, 0.9999)
    ent_coef    = trial.suggest_float("ent_coef", 1e-4, 0.05, log=True)
    n_steps     = trial.suggest_categorical("n_steps", [1024, 2048, 4096, 8192])
    batch_size  = trial.suggest_categorical("batch_size", [64, 128, 256, 512])
    gae_lambda  = trial.suggest_float("gae_lambda", 0.90, 0.99)
    n_epochs    = trial.suggest_categorical("n_epochs", [5, 10, 20])
    clip_range  = trial.suggest_float("clip_range", 0.10, 0.40)
    arch_key    = trial.suggest_categorical("net_arch", list(NET_ARCH_MAP))

    # batch_size must divide n_steps * NUM_ENVS — enforce by clamping
    total_rollout = n_steps * NUM_ENVS
    if batch_size > total_rollout:
        batch_size = total_rollout

    log_dir = f"./logs_hpo/trial_{trial.number:03d}/"
    os.makedirs(log_dir, exist_ok=True)

    vec_env = SubprocVecEnv([make_train_env(i, log_dir) for i in range(NUM_ENVS)])

    model = MaskablePPO(
        "MultiInputPolicy", vec_env,
        learning_rate=lr,
        gamma=gamma,
        ent_coef=ent_coef,
        n_steps=n_steps,
        batch_size=batch_size,
        gae_lambda=gae_lambda,
        n_epochs=n_epochs,
        clip_range=clip_range,
        policy_kwargs=dict(net_arch=NET_ARCH_MAP[arch_key]),
        verbose=0,
        seed=trial.number * 17 + 42,
        tensorboard_log=log_dir,
        device="cpu",
    )

    val_circuits = get_val_circuits()
    cb = HPOCallback(trial, val_circuits, eval_freq=EVAL_FREQ, verbose=1)

    try:
        model.learn(
            total_timesteps=TRIAL_TIMESTEPS,
            callback=[cb],
            progress_bar=False,
            reset_num_timesteps=True,
        )
    except optuna.TrialPruned:
        vec_env.close()
        raise
    except Exception as e:
        vec_env.close()
        raise optuna.exceptions.StorageInternalError(str(e)) from e

    final_reward = evaluate_model(model, val_circuits)
    vec_env.close()
    return final_reward


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Suppress Optuna's per-step logs; keep our own prints
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Pre-generate validation set once before any trial forks processes
    _ = get_val_circuits()

    sampler = TPESampler(n_startup_trials=5, seed=42)
    pruner  = MedianPruner(n_startup_trials=5, n_warmup_steps=2)

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STORAGE,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    completed = len([t for t in study.trials
                     if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = max(0, N_TRIALS - completed)

    print(f"=== HPO Study: '{STUDY_NAME}' ===")
    print(f"    storage:   {STORAGE}")
    print(f"    trials:    {N_TRIALS} total  ({completed} done, {remaining} to run)")
    print(f"    timesteps: {TRIAL_TIMESTEPS:,} per trial  |  envs: {NUM_ENVS}")
    print(f"    eval_freq: {EVAL_FREQ:,} steps  |  val_circuits: {N_VAL_CIRCUITS}")
    print()

    study.optimize(objective, n_trials=remaining, show_progress_bar=True)

    # ── Summary ────────────────────────────────────────────────────────────────
    best = study.best_trial
    print(f"\n{'='*60}")
    print(f"Best trial: #{best.number}  |  val_reward = {best.value:.3f}")
    print(f"{'='*60}")
    print("Hyperparameters:")
    for k, v in best.params.items():
        print(f"  {k:20s} = {v}")

    df = study.trials_dataframe()
    df.to_csv("hpo_results.csv", index=False)
    print(f"\nFull results → hpo_results.csv")
    print(f"Optuna dashboard: optuna-dashboard {STORAGE}")
