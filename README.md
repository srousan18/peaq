# Peaq: Reinforcement Learning for Memory-Aware Equivalence Checking of Quantum Circuits

Code for the AAAI-27 paper

> Suhaib Al-Rousan, Christian Schilling, Max Tschaikowski, Kim Guldstrand Larsen.
> *Reinforcement Learning for Memory-Aware Equivalence Checking of Quantum Circuits.*
> AAAI Conference on Artificial Intelligence (AAAI-27).

Decision-diagram (DD) equivalence checking multiplies the gates of two circuits onto one
DD and tests whether the result is the identity; the order of the gates decides how
large the intermediate DDs get. **Peaq** learns this order with masked PPO: at every step
it picks one gate from the current frontiers of both circuits. **Cluster** is a sound
preprocessing step that removes locally equivalent regions before any DD is built.

## Installation

Python 3.12 (developed with 3.12.2).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Run all commands from the repository root. The examples below write `python` for
`.venv/bin/python`.

## Checking two circuits with a trained policy

The five trained policies are `ppo_identity_keeper_v4_general_1525.zip` and
`ppo_identity_keeper_v4_general_s{2024,7777,314,9999}.zip`.

```bash
python check_pair.py circuits/alg/qaoa_10q.qasm circuits/compiled/qaoa_10q.qasm
python check_pair.py circuits/alg/qaoa_10q.qasm circuits/compiled/qaoa_10q.qasm --cluster
```

```
10 qubits, 82 + 282 gates
verdict:       equivalent
peak DD nodes: 7
steps:         364
time:          0.277 s
```

The same from Python:

```python
from qiskit import QuantumCircuit
from sb3_contrib import MaskablePPO

from functional_cluster_profiler import preprocess_functional_clusters
from identity_keeper_env import IdentityKeeperEnv

qc1 = QuantumCircuit.from_qasm_file("circuits/alg/qaoa_10q.qasm")
qc2 = QuantumCircuit.from_qasm_file("circuits/compiled/qaoa_10q.qasm")

# Optional: Cluster (always pass sound=True; sound=False is the submitted, unsound rule).
# If r["fully_verified"] is True, Cluster removed every gate and the pair is equivalent.
r = preprocess_functional_clusters(qc1, qc2, sound=True)
qc1, qc2 = r["reduced_qc1"], r["reduced_qc2"]

model = MaskablePPO.load("ppo_identity_keeper_v4_general_1525", device="cpu")
env = IdentityKeeperEnv(qc1, qc2,
                        max_action_slots=20,      # W: visible frontier gates per circuit
                        max_peek_gates=4,         # K: candidates per circuit with a peek
                        dd_limit=20000,           # node limit
                        max_steps=max(3000, qc1.size() + qc2.size() + 10),
                        identity_tolerance=1e-8)  # identity test as in MQT QCEC
obs, _ = env.reset()
done = False
while not done:
    action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

print(info["result"])          # solved (equivalent) | failed (not equivalent) | exploded | timeout
print(info["max_nodes_peak"])  # peak DD nodes along the schedule
print(env.keeper.node_count)   # size of the current DD (e.g. to record it after every step)
```

## Training

```bash
SEED=1525 python train_keeper_DD.py      # one policy: 1e7 steps, 4 parallel environments
python train_seeds.py                    # seeds 2024, 7777, 314, 9999 one after another
```

The training circuits are generated on the fly (`dynamic_circuits.py`), with a
curriculum from 6 to 20 qubits. `train_keeper_DD.py` is configured through environment
variables:

| Variable | Default | Meaning |
|---|---|---|
| `SEED` | 1525 | random seed |
| `TOTAL_TIMESTEPS` | 10000000 | training steps |
| `NUM_ENVS` | 4 | parallel environments |
| `MAX_SLOTS`, `MAX_PEEK` | 20, 4 | W and K |
| `REWARD_WEIGHTS` | `{}` | JSON overrides of the reward weights (`DEFAULT_REWARD_WEIGHTS` in `identity_keeper_env.py`) |
| `DISABLED_COLS`, `DISABLED_GLOBALS` | empty | feature columns to zero (ablations) |
| `CHECKPOINT_STEPS` | empty | extra checkpoints, e.g. `1000000,3000000` |
| `OUT_DIR`, `LOG_DIR`, `RUN_NAME` | `.`, `./logs_v4_general_s<SEED>/` | output locations |
| `RESUME_MODEL` | empty | continue training from a saved model |
| `PROGRESS_BAR` | 1 | progress bar on or off |

The model is saved as `<OUT_DIR>/ppo_identity_keeper_v4_general_s<SEED>.zip`; TensorBoard
and monitor logs go to `LOG_DIR` (the logs of the five trained policies are in
`logs_v4_general*/`). A quick test run:

```bash
TOTAL_TIMESTEPS=5000 NUM_ENVS=2 OUT_DIR=/tmp/peaq LOG_DIR=/tmp/peaq/logs/ python train_keeper_DD.py
```

**Hyperparameter search.** `python hpo_optuna.py` runs the Optuna study (`N_TRIALS`,
`TRIAL_TIMESTEPS`, `NUM_ENVS`, `STUDY_NAME`). The study of the paper, 30 trials of 10⁶
steps (16 completed, 14 pruned, best: trial 23), is stored in `qcec_rl_hpo.db`. The
script counts only completed trials toward `N_TRIALS`, so running it with the default
`STUDY_NAME` adds trials to that study; use a new `STUDY_NAME` for a fresh search.

**Variants on a SLURM cluster.** `cluster/make_train_tasks.py` writes the training
queues of the retrained variants (feature ablations, reward and window sensitivity),
`cluster/submit.sh` and `cluster/run_queue.sbatch` run them, and
`cluster/make_eval_tasks.py` writes the evaluation queues of their checkpoints.

## Running the tests

```bash
python -m unittest -v tests/test_cluster_soundness.py
```

The tests check that Cluster preserves the verdict (exact unitaries before and after
preprocessing) on the known counterexamples of the submitted rule and on randomized
patterns, and that on MQT Bench pairs it certifies the same pairs as the submitted rule.

## Evaluating Peaq and the baselines

`experiments/rebuttal_eval.py` runs any set of schedulers on a benchmark suite. Every
(pair, method, preprocessing) run happens in its own process with a time limit
(`--timeout`, default 60 s) and a limit of 2·10⁴ DD nodes; each run appends one JSON line
to `--out`, and runs already in that file are skipped, so a command can be restarted.

```bash
# Peaq (all five policies) and the fixed schemes of MQT QCEC on MQT Bench, without and with Cluster
python experiments/rebuttal_eval.py --suite mqtbench \
    --methods rl_s1525 rl_s2024 rl_s7777 rl_s314 rl_s9999 lin_naive lin_proportional_dyn lin_lookahead \
    --prep none sound --identity-tolerance 1e-8 --out out/mqtbench.jsonl

# MQT QCEC itself (C++): default configuration and without ZX
python experiments/rebuttal_eval.py --suite mqtbench --methods mqtqcec_default mqtqcec_default_nozx \
    --prep none --out out/mqtbench_qcec.jsonl

# Only some pairs, or list the runs without executing them
python experiments/rebuttal_eval.py --suite random --pairs random_17 random_40 --methods rl_s1525 greedy_peek --prep none --out out/x.jsonl
python experiments/rebuttal_eval.py --suite arch --dry-run --out out/x.jsonl
```

Further options: `--families`, `--max-qubits`, `--max-gates`, `--reference
{equivalent,not_equivalent}`, and `--models runs/<group>/<id>/model.zip` to evaluate
your own trained policies (their settings are read from the run's `logs/config.json`).

### Methods

| `--methods` | Scheduler |
|---|---|
| `rl_s1525`, `rl_s2024`, `rl_s7777`, `rl_s314`, `rl_s9999` | Peaq, the five trained policies |
| `lin_naive` | baseline: alternate between the circuits, gates in circuit order |
| `lin_proportional_dyn` | baseline: MQT QCEC's proportional scheme (ratio recomputed every round) |
| `lin_proportional` | baseline: proportional with a fixed ratio from the gate counts |
| `lin_lookahead` | baseline: one-step lookahead, apply the side with the smaller DD |
| `qcec_naive`, `qcec_proportional`, `qcec_proportional_dyn`, `qcec_lookahead` | the same baselines taking the first gate of Peaq's frontier (lowest qubit) instead of circuit order |
| `greedy_peek` | same candidates and peeks as Peaq, takes the smallest peeked peak increase |
| `greedy_peek_match`, `greedy_peek_k20` | greedy preferring matched gates; greedy with K = 20 |
| `beam_b2`, `beam_b4`, `beam_b8` | beam search over Peaq's candidates, beam width 2, 4, 8 |
| `exact_opt` | exact minimum peak over all schedules (small pairs only) |
| `mqtqcec_default`, `mqtqcec_default_nozx` | MQT QCEC 3.5.0, default configuration, with and without ZX |
| `mqtqcec_alt_naive`, `mqtqcec_alt_proportional`, `mqtqcec_alt_lookahead`, `mqtqcec_alt_proportional_noopt`, `mqtqcec_zx`, `mqtqcec_sim` | MQT QCEC with a single checker |

### Preprocessing

Default: `none sound original`. `--prep none` (no preprocessing), `sound` (Cluster with bounds κ₁ = 2, κ₂ = 3, μ = 4,
ν = 3), `sound:k1=..,k2=..,nu=..,mu=..` (other bounds; `nu=n` is the pair's qubit count),
and `original` (the submitted rule, which is not sound; only for comparison).

### Suites

| `--suite` | Pairs | Content |
|---|---|---|
| `mqtbench` | 185 | MQT Bench, ten families, 2-20 qubits: algorithm level vs. Qiskit O3 on {R_Z, √X, X, CX} (156 equivalent) |
| `mutants` | 95 | non-equivalent mutants of MQT Bench pairs |
| `random` | 969 | random equivalent pairs, 4-30 qubits |
| `extrap` | 90 | MQT Bench, 21-30 qubits |
| `transfer` | 343 | Qiskit optimization levels 0-3 and three other gate sets |
| `arch` | 343 | seven routed device targets (heavy-hex, ring, grid, all-to-all, line) |
| `tket` | 98 | compiled with TKET (two strategies) |
| `scale` | 36 | MQT Bench, 32-64 qubits |

`circuits/` holds the MQT Bench QASM files (`alg/`: algorithm level, `compiled/`: Qiskit
O3). Pairs whose transpilation depends on the platform are cached in
`results/rebuttal/pairs/`; rebuilding the TKET pairs needs `pytket`
(`experiments/compile_tket.py`).

### Output

One JSON object per run, with among others `pair_id`, `num_qubits`, `reference`,
`method`, `prep`, `result_status` (`EQ`, `NEQ`, `INCONCLUSIVE_NODES`,
`INCONCLUSIVE_TIME`, ...), `is_correct`, `peak_retained_dd_nodes` (peak DD along the
schedule), `peak_peek_dd_nodes` (including peeks), `time_total_s`, `steps`, and
`num_gates_reduced` (gates left after Cluster).

### Running a baseline on one pair

`inference_baselines.py` runs the fixed schemes on one MQT Bench pair (the circuit name
selects `circuits/alg/<name>.qasm` and `circuits/compiled/<name>.qasm`) and plots the DD
size after every step; `benchmark_qcec_python_updated.py` runs them on all MQT Bench
pairs and writes `benchmark_qcec_python_linear.csv`.

```bash
python inference_baselines.py qaoa_8q --output qaoa_8q_baselines.png
python inference_baselines.py dj_10q --methods qcec_naive qcec_lookahead
python benchmark_qcec_python_updated.py
```

In these two scripts, `qcec_proportional` is the proportional scheme with a fixed ratio
(`lin_proportional` above), and the DD limit is 6·10⁴ nodes. The paper's numbers come
from `rebuttal_eval.py --methods lin_*` (2·10⁴ nodes, 60 s). All of them take each
circuit's gates in circuit order, which corresponds to MQT QCEC with its default circuit
optimizations (gate reordering, single-qubit gate fusion, SWAP reconstruction, permutation
elision) disabled, as in `mqtqcec_alt_proportional_noopt`.

## Reproducing the paper's tables and figures

The results of all experiments are in `results/rebuttal/` (the commands that produced
them are in `results/rebuttal/laptop_queue*.txt` and `results/rebuttal/run_*.sh`). The
tables and figures are generated from them:

```bash
python experiments/camera_ready_outputs.py out/    # main-text tables and figures
python experiments/camera_ready_appendix.py out/   # appendix tables
python experiments/identity_audit_summary.py       # identity-test statistics
```

Timings in the paper were measured on a 2024 MacBook Air (Apple M3, 16 GB). Peak node
counts do not depend on the machine, but on a few numerically hard pairs mqt.core's
floating-point handling can change a peak between runs (12 of 26,066 reruns).

## Repository layout

```
check_pair.py                   check two circuits with a trained policy
inference_baselines.py          fixed schemes on one pair, with a DD-size plot
benchmark_qcec_python_updated.py  fixed schemes on all MQT Bench pairs
identity_keeper_env.py          Peaq's environment (frontier boards, peeks, rewards)
basic_checker.py                DD state on mqt.core: gate application, peeks, identity test
identity_keeper_env_updated.py  environment on each circuit's gate sequence (circuit-order baselines)
basic_checker_updated.py        DD state for that environment
functional_cluster_profiler.py  Cluster preprocessing
dynamic_circuits.py             training-circuit generator
train_keeper_DD.py              training
train_seeds.py                  training of the remaining seeds
hpo_optuna.py                   hyperparameter search
ppo_identity_keeper_v4_*.zip    trained policies
experiments/
  rebuttal_eval.py              evaluation of Peaq and the baselines
  frontier_search.py            beam search and exact minimum peak
  mutate.py, run_p1.py, run_p7.py, run_random_entanglement.py,
  compile_tket.py, check_permuted_pairs.py      benchmark pairs
  camera_ready_outputs.py, camera_ready_appendix.py, rebuttal_tables.py,
  identity_audit_summary.py                     tables and figures
cluster/                        SLURM scripts for the retrained variants
tests/                          Cluster soundness tests
circuits/                       MQT Bench circuits
results/                        evaluation results and pair caches
```

## Citation

```bibtex
@inproceedings{alrousan2027peaq,
  title     = {Reinforcement Learning for Memory-Aware Equivalence Checking of Quantum Circuits},
  author    = {Al-Rousan, Suhaib and Schilling, Christian and Tschaikowski, Max and Larsen, Kim Guldstrand},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT, see `LICENSE`. The circuits in `circuits/` are from
[MQT Bench](https://www.cda.cit.tum.de/mqtbench/).
