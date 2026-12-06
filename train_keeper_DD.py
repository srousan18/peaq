import os

# --- FORCE SINGLE THREADING ---
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["QISKIT_PARALLEL"] = "FALSE"
os.environ["RAYON_RS_NUM_CPUS"] = "1"

import json
import socket
import subprocess
import sys
import time

import gymnasium as gym
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from identity_keeper_env import DEFAULT_REWARD_WEIGHTS, IdentityKeeperEnv
from dynamic_circuits import DynamicCircuitGenerator, StaticCircuitGenerator

torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "1")))


# IMPORTANT:
# - difficulty=3 is intentional: algorithmic circuit vs optimized hardware-basis circuit.
# - auto_ff=False is intentional in training: the agent must learn cancellations itself.
# - Because the observation shape changed, do not resume an older model unless it was
#   trained with this exact updated environment.


TRAIN_DIFFICULTY = int(os.getenv("TRAIN_DIFFICULTY", "3"))
TRAIN_SPECIALTY = os.getenv("TRAIN_SPECIALTY", "general")  # general | entangled | parametric | template
SEED           = int(os.getenv("SEED", "1525"))
LOG_DIR        = os.getenv("LOG_DIR", f"./logs_v4_{TRAIN_SPECIALTY}_s{SEED}/")
TOTAL_TIMESTEPS = int(os.getenv("TOTAL_TIMESTEPS", "10000000"))
NUM_ENVS       = int(os.getenv("NUM_ENVS", "4"))
RESUME_MODEL   = os.getenv("RESUME_MODEL", "")


def _int_set(text):
    return frozenset(int(x) for x in text.replace(",", " ").split())


# Rebuttal sweeps (defaults reproduce the submitted v4 setup):
#   RUN_NAME / OUT_DIR   where the final model is saved
#   MAX_SLOTS (W), MAX_PEEK (K)
#   DISABLED_COLS        board columns zeroed, e.g. "7 8 9"
#   DISABLED_GLOBALS     global-context indices zeroed, e.g. "11 12"
#   REWARD_WEIGHTS       JSON overrides of DEFAULT_REWARD_WEIGHTS, e.g. '{"w_peak": 3.2}'
#   CHECKPOINT_STEPS     extra saves, e.g. "1000000 3000000 5000000"
#   FIX_TRACE=1          trace features/reward use |Tr(D)|/2^n (see IdentityKeeper.fix_trace)
RUN_NAME         = os.getenv("RUN_NAME", f"ppo_identity_keeper_v4_{TRAIN_SPECIALTY}_s{SEED}")
OUT_DIR          = os.getenv("OUT_DIR", ".")
MAX_SLOTS        = int(os.getenv("MAX_SLOTS", "20"))
MAX_PEEK         = int(os.getenv("MAX_PEEK", "4"))
DISABLED_COLS    = _int_set(os.getenv("DISABLED_COLS", ""))
DISABLED_GLOBALS = _int_set(os.getenv("DISABLED_GLOBALS", ""))
REWARD_WEIGHTS   = json.loads(os.getenv("REWARD_WEIGHTS", "{}"))
CHECKPOINT_STEPS = sorted(_int_set(os.getenv("CHECKPOINT_STEPS", "")))
PROGRESS_BAR     = os.getenv("PROGRESS_BAR", "1") == "1"
FIX_TRACE        = os.getenv("FIX_TRACE", "0") == "1"

ENV_KWARGS = dict(
    max_action_slots=MAX_SLOTS,
    max_peek_gates=MAX_PEEK,
    disabled_cols=DISABLED_COLS,
    disabled_globals=DISABLED_GLOBALS,
    reward_weights=REWARD_WEIGHTS,
    fix_trace=FIX_TRACE,
)


class StepCheckpointCallback(BaseCallback):
    """Save the model the first time num_timesteps crosses each threshold."""

    def __init__(self, steps, path_prefix, verbose=0):
        super().__init__(verbose)
        self.pending = list(steps)
        self.path_prefix = path_prefix

    def _on_step(self) -> bool:
        while self.pending and self.num_timesteps >= self.pending[0]:
            step = self.pending.pop(0)
            self.model.save(f"{self.path_prefix}_{step}")
            print(f"--- Checkpoint saved at {self.num_timesteps} steps ---")
        return True


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return None


def write_run_config(path, **extra):
    import mqt.core
    import numpy
    import qiskit
    import sb3_contrib
    import stable_baselines3

    config = {
        "run_name": RUN_NAME, "seed": SEED, "total_timesteps": TOTAL_TIMESTEPS,
        "num_envs": NUM_ENVS, "train_difficulty": TRAIN_DIFFICULTY,
        "train_specialty": TRAIN_SPECIALTY, "max_slots": MAX_SLOTS, "max_peek": MAX_PEEK,
        "disabled_cols": sorted(DISABLED_COLS), "disabled_globals": sorted(DISABLED_GLOBALS),
        "reward_weights": {**DEFAULT_REWARD_WEIGHTS, **REWARD_WEIGHTS},
        "reward_overrides": REWARD_WEIGHTS, "checkpoint_steps": CHECKPOINT_STEPS,
        "fix_trace": FIX_TRACE,
        "resume_model": RESUME_MODEL or None, "git_commit": _git_commit(),
        "host": socket.gethostname(), "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        "python": sys.version.split()[0],
        "versions": {
            "torch": torch.__version__, "numpy": numpy.__version__, "qiskit": qiskit.__version__,
            "mqt.core": mqt.core.__version__, "stable_baselines3": stable_baselines3.__version__,
            "sb3_contrib": sb3_contrib.__version__,
        },
        **extra,
    }
    with open(path, "w") as f:
        json.dump(config, f, indent=2)


class ExtendedCurriculumCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.current_phase = 0

    def _update_envs(self, max_qubits):
        """Push curriculum changes into every subprocess."""
        self.training_env.env_method(
            "set_curriculum",
            difficulty=TRAIN_DIFFICULTY,
            max_qubits=max_qubits,
        )

    def _on_step(self) -> bool:
        # Difficulty intentionally stays fixed at TRAIN_DIFFICULTY, usually 3.
        # The curriculum changes qubit scale only.
        phases = [
            (3_500_000, 8, 20, "FINAL PHASE: 20 Qubits"),
            (3_000_000, 7, 18, "PHASE 7: 18 Qubits"),
            (2_500_000, 6, 16, "PHASE 6: 16 Qubits"),
            (2_000_000, 5, 14, "PHASE 5: 14 Qubits"),
            (1_500_000, 4, 12, "PHASE 4: 12 Qubits"),
            (1_000_000, 3, 10, "PHASE 3: 10 Qubits"),
            (500_000, 2, 8, "PHASE 2: 8 Qubits"),
            (1, 1, 6, "PHASE 1: 6 Qubits"),
        ]

        for threshold, phase_id, max_q, label in phases:
            if self.num_timesteps >= threshold and self.current_phase < phase_id:
                print(f"--- {label} | Difficulty {TRAIN_DIFFICULTY} | Specialty {TRAIN_SPECIALTY} ---")
                self._update_envs(max_qubits=max_q)
                self.current_phase = phase_id
                break
        return True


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


def make_val_env(max_slots=MAX_SLOTS, log_dir=LOG_DIR):
    temp_gen = DynamicCircuitGenerator(
        min_qubits=10,
        max_qubits=20,
        min_depth=5,
        max_depth=15,
        difficulty=TRAIN_DIFFICULTY,
        specialty=TRAIN_SPECIALTY,
    )
    fixed_circuits = [temp_gen.generate() for _ in range(20)]
    static_gen = StaticCircuitGenerator(fixed_circuits)

    dummy_qc = fixed_circuits[0][0]
    env = IdentityKeeperEnv(
        dummy_qc,
        dummy_qc,
        max_steps=500,
        auto_ff=False,
        **{**ENV_KWARGS, "max_action_slots": max_slots},
    )
    env = DynamicEnvWrapper(env, static_gen)
    env = ActionMasker(env, _mask_fn)
    env = Monitor(env, filename=os.path.join(log_dir, "eval_monitor.csv"))
    return env


def make_train_env(rank, log_dir):
    def _init():
        train_gen = DynamicCircuitGenerator(
            min_qubits=4,
            max_qubits=6,
            min_depth=5,
            max_depth=15,
            difficulty=TRAIN_DIFFICULTY,
            specialty=TRAIN_SPECIALTY,
        )

        dummy_qc, _ = train_gen.generate()
        env = IdentityKeeperEnv(
            dummy_qc,
            dummy_qc,
            max_steps=500,
            auto_ff=False,
            **ENV_KWARGS,
        )
        env = DynamicEnvWrapper(env, train_gen)
        env = ActionMasker(env, _mask_fn)
        env = Monitor(env, filename=os.path.join(log_dir, f"training_monitor_{rank}.csv"))
        env.reset(seed=42 + rank)
        return env
    return _init


if __name__ == "__main__":
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_name = os.path.join(OUT_DIR, RUN_NAME)
    config_path = os.path.join(LOG_DIR, "config.json")
    write_run_config(config_path, status="running")
    t_start = time.time()

    env = SubprocVecEnv([make_train_env(i, LOG_DIR) for i in range(NUM_ENVS)])
    eval_env = make_val_env(max_slots=MAX_SLOTS, log_dir=LOG_DIR)

    curr_callback = ExtendedCurriculumCallback()
    eval_callback = MaskableEvalCallback(
        eval_env,
        best_model_save_path=LOG_DIR,
        log_path=LOG_DIR,
        eval_freq=max(50_000 // NUM_ENVS, 1),
        n_eval_episodes=3,
        deterministic=True,
        render=False,
    )

    print(
        f"--- Launching Training | envs={NUM_ENVS} | difficulty={TRAIN_DIFFICULTY} "
        f"| specialty={TRAIN_SPECIALTY} | log_dir={LOG_DIR} | W={MAX_SLOTS} K={MAX_PEEK} "
        f"| cols_off={sorted(DISABLED_COLS)} globals_off={sorted(DISABLED_GLOBALS)} "
        f"| reward_overrides={REWARD_WEIGHTS} ---"
    )

    if RESUME_MODEL:
        print(f"Loading model from {RESUME_MODEL}")
        model = MaskablePPO.load(
            RESUME_MODEL,
            env=env,
            device="cpu",
            learning_rate=1e-4,
        )
        reset_timesteps = False
    else:
        print("Starting fresh model. This is recommended after observation-shape changes.")
        model = MaskablePPO(
            "MultiInputPolicy",
            env,
            verbose=1,
            # Hyperparameters tuned via Optuna (30-trial TPE study, 1M steps/trial).
            # Strongest signals: gamma 0.99→0.954 (all top-10 trials agree),
            # batch_size 256→512 (9/10), net_arch 256x2→256-128 (9/10),
            # n_steps 4096→2048 (8/10).
            learning_rate=3.5e-4,   # was 1e-4
            gamma=0.954,            # was 0.99  — shorter horizon suits local cancellations
            ent_coef=0.00134,       # was 0.01  — less exploration pressure needed
            n_steps=2048,           # was 4096
            batch_size=512,         # was 256
            gae_lambda=0.924,       # was 0.95 (SB3 default)
            n_epochs=10,
            clip_range=0.126,       # was 0.2 (SB3 default)
            seed=SEED,
            policy_kwargs=dict(net_arch=[256, 128]),  # was [256, 256]
            tensorboard_log=LOG_DIR,
            device="cpu",
        )
        reset_timesteps = True

    callbacks = [curr_callback]
    if CHECKPOINT_STEPS:
        callbacks.append(StepCheckpointCallback(CHECKPOINT_STEPS, out_name))

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        # callback=[curr_callback, eval_callback],
        callback=callbacks,
        progress_bar=PROGRESS_BAR,
        reset_num_timesteps=reset_timesteps,
    )

    model.save(out_name)
    hours = (time.time() - t_start) / 3600
    write_run_config(config_path, status="finished", train_hours=round(hours, 4),
                     final_timesteps=int(model.num_timesteps), model_path=out_name + ".zip")
    print(f"--- Training Finished in {hours:.2f}h. Saved: {out_name} ---")
