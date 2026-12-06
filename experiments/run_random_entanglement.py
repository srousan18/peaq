"""
experiments/run_random_entanglement.py
=======================================
Hypothesis test: Peaq (RL, seed 1525) and Peaq+Cluster perform relatively
better when 2-qubit gates act on far-apart qubits and circuits have high
entanglement density.

Circuit generation
------------------
- Random algorithmic circuits: n_qubits ∈ [N_MIN, N_MAX], random depth.
- 2-qubit gates (CX, CZ, SWAP, RZZ) applied to uniformly random qubit
  pairs — any distance, not restricted to adjacent qubits.
- Wide range of random rotation angles ∈ [0, 2π].
- Compiled version: transpile(alg, basis_gates=["rz","sx","x","cx"],
  optimization_level=3).  Both sides are equivalent by construction.
- MQT QCEC is run first as a sanity check; any circuit it marks
  non-equivalent is skipped (should not occur for valid transpilations).

Circuit characterisation columns (written to CSV)
--------------------------------------------------
  circuit_id, n_qubits, n_gates_alg, n_gates_comp,
  n_2q_alg          — number of 2-qubit gates in alg circuit
  mean_qubit_dist    — mean |q_ctrl - q_tgt| across all 2-qubit gates
  max_qubit_dist     — max  |q_ctrl - q_tgt|
  cx_density         — n_2q_alg / n_gates_alg
  mqt_verified       — True if MQT QCEC confirmed equivalence

Methods
-------
  mqt_qcec              — MQT QCEC out-of-the-box (sanity / reference)
  rl_s1525              (preprocessing=False)
  rl_s1525              (preprocessing=True)   ← Peaq+Cluster
  qcec_naive            — via identity_keeper_env_updated (same as P1)
  qcec_proportional
  qcec_lookahead

Run:
    .venv/bin/python experiments/run_random_entanglement.py
    .venv/bin/python experiments/run_random_entanglement.py --n-circuits 100
    .venv/bin/python experiments/run_random_entanglement.py --n-qubits-min 6 --n-qubits-max 16
    .venv/bin/python experiments/run_random_entanglement.py --no-classical
    .venv/bin/python experiments/run_random_entanglement.py --output results/px_random.csv
"""

import argparse
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd
from mqt import qcec as mqt_qcec_lib
from qiskit import QuantumCircuit, transpile
from sb3_contrib import MaskablePPO

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

from identity_keeper_env import IdentityKeeperEnv
from identity_keeper_env_updated import IdentityKeeperEnv as UpdatedEnv
from functional_cluster_profiler import preprocess_functional_clusters

# ── Configuration ──────────────────────────────────────────────────────────────

RL_MODEL_PATH  = os.path.join(_REPO, "ppo_identity_keeper_v4_general_1525")
RL_MAX_STEPS   = 50_000
DD_LIMIT       = 60_000
CLS_TIMEOUT    = 60          # seconds per classical run

OUTPUT_CSV     = os.path.join(_REPO, "results", "px_random_entanglement.csv")

# Gate pools — 2-qubit gates drawn separately at a controlled probability
_ROT_GATES  = ["rx", "ry", "rz"]           # parametric, random angle — main bulk
_CLIFF_GATES = ["h", "x", "s", "t"]        # non-parametric single-qubit
_TWO_Q_GATES = ["cx", "cz", "rzz"]         # entangling; rzz is also parametric

# 2-qubit gate probability per layer for each entanglement tier
_ENT_PROB = {"low": 0.10, "mid": 0.25}

COMP_GATE_SET  = ["rz", "sx", "x", "cx"]

CLASSICAL_METHODS = ["qcec_naive", "qcec_proportional", "qcec_lookahead"]


# ── Circuit generation ─────────────────────────────────────────────────────────

def _circuit_metrics(qc: QuantumCircuit) -> dict:
    """Compute characterisation metrics for the algorithmic circuit."""
    n_2q = 0
    distances = []
    for inst in qc.data:
        if inst.operation.num_qubits == 2:
            q0 = qc.find_bit(inst.qubits[0]).index
            q1 = qc.find_bit(inst.qubits[1]).index
            n_2q += 1
            distances.append(abs(q0 - q1))
    n_total = len(qc.data)
    return {
        "n_gates_alg":    n_total,
        "n_2q_alg":       n_2q,
        "mean_qubit_dist": float(np.mean(distances)) if distances else 0.0,
        "max_qubit_dist":  int(max(distances))        if distances else 0,
        "cx_density":      n_2q / n_total             if n_total > 0 else 0.0,
    }


def generate_random_circuit(n_qubits: int, rng: np.random.Generator,
                             entanglement: str = "low",
                             min_layers: int = 12, max_layers: int = 50) -> QuantumCircuit:
    """
    Random circuit dominated by parametric rotation gates (rx/ry/rz with
    uniformly random angles) and a controlled fraction of 2-qubit gates.

    entanglement="low"  → ~10% of layers are 2-qubit gates
    entanglement="mid"  → ~25% of layers are 2-qubit gates

    2-qubit gates are applied to uniformly random qubit pairs (any distance).
    """
    qc = QuantumCircuit(n_qubits)
    n_layers  = int(rng.integers(min_layers, max_layers + 1))
    two_q_prob = _ENT_PROB[entanglement]

    for _ in range(n_layers):
        q = int(rng.integers(0, n_qubits))

        if n_qubits >= 2 and float(rng.random()) < two_q_prob:
            # 2-qubit gate on random pair
            q2 = int(rng.integers(0, n_qubits))
            while q2 == q:
                q2 = int(rng.integers(0, n_qubits))
            gate = rng.choice(_TWO_Q_GATES)
            if gate == "cx":
                qc.cx(q, q2)
            elif gate == "cz":
                qc.cz(q, q2)
            elif gate == "rzz":
                qc.rzz(float(rng.uniform(0, 2 * np.pi)), q, q2)
        else:
            # Single-qubit gate — weight rotation gates 3:1 over Clifford
            if float(rng.random()) < 0.75:
                gate = rng.choice(_ROT_GATES)
                angle = float(rng.uniform(0, 2 * np.pi))
                if gate == "rx":
                    qc.rx(angle, q)
                elif gate == "ry":
                    qc.ry(angle, q)
                elif gate == "rz":
                    qc.rz(angle, q)
            else:
                gate = rng.choice(_CLIFF_GATES)
                if gate == "h":
                    qc.h(q)
                elif gate == "x":
                    qc.x(q)
                elif gate == "s":
                    qc.s(q)
                elif gate == "t":
                    qc.t(q)

    return qc


def make_circuit_pair(n_qubits: int, rng: np.random.Generator,
                      seed_transpiler: int,
                      entanglement: str = "low") -> tuple[QuantumCircuit, QuantumCircuit, dict]:
    """Return (qc_alg, qc_comp, metrics) — equivalent by construction."""
    qc_alg = generate_random_circuit(n_qubits, rng, entanglement=entanglement)
    if len(qc_alg.data) == 0:
        qc_alg.h(0)
    metrics = _circuit_metrics(qc_alg)
    metrics["entanglement_level"] = entanglement
    qc_comp = transpile(
        qc_alg,
        basis_gates=COMP_GATE_SET,
        optimization_level=3,
        seed_transpiler=seed_transpiler,
    )
    metrics["n_gates_comp"] = len(qc_comp.data)
    return qc_alg, qc_comp, metrics


# ── RL runner ──────────────────────────────────────────────────────────────────

def run_rl(model: MaskablePPO, qc1: QuantumCircuit,
           qc2: QuantumCircuit, preprocessing: bool) -> dict:
    prep_time = 0.0
    fully_verified = False
    gates_saved_qc1 = gates_saved_qc2 = None

    if preprocessing:
        t0 = time.time()
        pre = preprocess_functional_clusters(qc1, qc2)
        prep_time = round(time.time() - t0, 6)
        gates_saved_qc1 = pre.get("gates_saved_qc1")
        gates_saved_qc2 = pre.get("gates_saved_qc2")
        if pre["fully_verified"]:
            return {
                "result":          "equivalent",
                "is_equivalent":   True,
                "peak_dd_nodes":   0,
                "total_steps":     0,
                "total_reward":    0.0,
                "total_wall_time": prep_time,
                "prep_time":       prep_time,
                "fully_verified_by_prep": True,
                "gates_saved_qc1": gates_saved_qc1,
                "gates_saved_qc2": gates_saved_qc2,
            }
        qc1, qc2 = pre["reduced_qc1"], pre["reduced_qc2"]

    env = IdentityKeeperEnv(qc1, qc2,
                             max_action_slots=20,
                             max_steps=RL_MAX_STEPS,
                             dd_limit=DD_LIMIT,
                             auto_ff=False)
    obs, _ = env.reset()
    done = False
    steps = 0
    total_reward = 0.0
    t_total = time.time()

    while not done:
        masks = env.action_masks()
        action, _ = model.predict(obs, action_masks=masks, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        steps += 1

    env.close()
    wall = round(time.time() - t_total + prep_time, 6)
    return {
        "result":          info.get("result", "unknown"),
        "is_equivalent":   info.get("is_equivalent", None),
        "peak_dd_nodes":   info.get("max_nodes_peak", 0),
        "total_steps":     steps,
        "total_reward":    round(total_reward, 4),
        "total_wall_time": wall,
        "prep_time":       prep_time,
        "fully_verified_by_prep": False,
        "gates_saved_qc1": gates_saved_qc1,
        "gates_saved_qc2": gates_saved_qc2,
    }


# ── MQT QCEC verification (sanity / ground-truth) ─────────────────────────────

_MQT_EQUIV_POS = {"equivalent", "equivalent_up_to_global_phase"}

def run_mqt_qcec(qc1: QuantumCircuit, qc2: QuantumCircuit,
                 timeout: int = CLS_TIMEOUT) -> dict:
    t0 = time.time()
    res  = mqt_qcec_lib.verify(qc1, qc2, timeout=timeout)
    wall = round(time.time() - t0, 6)
    data = res.json()
    raw  = data.get("equivalence", "no_information")
    if raw in _MQT_EQUIV_POS:
        result, is_eq = "equivalent", True
    elif raw in ("not_equivalent", "probably_not_equivalent"):
        result, is_eq = "not_equivalent", False
    else:
        result, is_eq = "no_information", None
    return {
        "result":          result,
        "is_equivalent":   is_eq,
        "peak_dd_nodes":   None,
        "total_steps":     None,
        "total_reward":    None,
        "total_wall_time": wall,
        "prep_time":       0.0,
        "fully_verified_by_prep": False,
        "gates_saved_qc1": None,
        "gates_saved_qc2": None,
    }


# ── Classical runner via identity_keeper_env_updated (mirrors benchmark_qcec_python_updated.py)

def _run_classical_updated(scheme: str, qc1: QuantumCircuit,
                            qc2: QuantumCircuit) -> dict:
    env = UpdatedEnv(qc1, qc2,
                     sequence_window=4,
                     max_steps=RL_MAX_STEPS,
                     dd_limit=DD_LIMIT,
                     reorder_mqt=False,
                     auto_cancel_identity_matches=False)
    obs, _ = env.reset()
    done  = False
    steps = 0
    env_time = 0.0
    info: dict = {}
    t0 = time.time()

    # Handle trivially-resolved case (boards already empty after reset)
    valid_left, valid_right = env.action_masks()
    if not valid_left and not valid_right:
        is_eq, _ = env.keeper.check_equivalence()
        env.close()
        return {
            "result":          "solved" if is_eq else "failed",
            "is_equivalent":   is_eq,
            "peak_dd_nodes":   getattr(env, "max_nodes_peak", 0),
            "total_steps":     0,
            "total_reward":    None,
            "total_wall_time": round(time.time() - t0, 6),
            "prep_time":       0.0,
            "fully_verified_by_prep": False,
            "gates_saved_qc1": None,
            "gates_saved_qc2": None,
        }

    static_left  = env.initial_left_count
    static_right = env.initial_right_count
    mini = min(static_left, static_right) if static_left > 0 and static_right > 0 else 1
    maxi = max(static_left, static_right) if static_left > 0 and static_right > 0 else 1
    ratio = max((maxi + (mini // 2)) // mini, 1)

    while not done:
        valid_left, valid_right = env.action_masks()

        if not valid_left and not valid_right:
            _, _, terminated, truncated, info = env.step(0)
            done = terminated or truncated
            break

        action = None
        if scheme == "qcec_naive":
            if steps % 2 == 0 and valid_left:
                action = 0
            elif valid_right:
                action = 1
            elif valid_left:
                action = 0

        elif scheme == "qcec_proportional":
            cyc = ratio + 1
            if valid_left and valid_right:
                if static_left >= static_right:
                    action = 0 if (steps % cyc) < ratio else 1
                else:
                    action = 1 if (steps % cyc) < ratio else 0
            elif valid_left:
                action = 0
            elif valid_right:
                action = 1

        elif scheme == "qcec_lookahead":
            if valid_left and not valid_right:
                action = 0
            elif valid_right and not valid_left:
                action = 1
            elif valid_left and valid_right:
                left_op  = env.board_left.current()
                right_op = env.board_right.current()
                sl = env.keeper.peek_left_size(left_op)   if left_op  is not None else float("inf")
                sr = env.keeper.peek_right_size(right_op) if right_op is not None else float("inf")
                action = 0 if sl <= sr else 1

        if action is None:
            action = 0 if valid_left else 1

        t1 = time.time()
        obs, _, terminated, truncated, info = env.step(action)
        env_time += time.time() - t1
        done = terminated or truncated
        steps += 1

    env.close()
    return {
        "result":          info.get("result", "unknown"),
        "is_equivalent":   info.get("is_equivalent", None),
        "peak_dd_nodes":   info.get("max_nodes_peak", 0),
        "total_steps":     steps,
        "total_reward":    None,
        "total_wall_time": round(time.time() - t0, 6),
        "prep_time":       0.0,
        "fully_verified_by_prep": False,
        "gates_saved_qc1": None,
        "gates_saved_qc2": None,
    }


def _cls_worker(scheme: str, qc1: QuantumCircuit, qc2: QuantumCircuit,
                result_q: mp.Queue) -> None:
    result_q.put(_run_classical_updated(scheme, qc1, qc2))


def run_classical(scheme: str, qc1: QuantumCircuit,
                  qc2: QuantumCircuit, timeout: int = CLS_TIMEOUT) -> dict:
    ctx = mp.get_context("fork")
    q: mp.Queue = ctx.Queue()
    p = ctx.Process(target=_cls_worker, args=(scheme, qc1, qc2, q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join(2)
        return {
            "result":          "timeout",
            "is_equivalent":   None,
            "peak_dd_nodes":   None,
            "total_steps":     None,
            "total_reward":    None,
            "total_wall_time": float(timeout),
            "prep_time":       0.0,
            "fully_verified_by_prep": False,
            "gates_saved_qc1": None,
            "gates_saved_qc2": None,
        }
    return q.get()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Random-circuit entanglement hypothesis experiment.")
    parser.add_argument("--n-circuits",    type=int, default=200,
                        help="Number of random circuits to generate (default: 200).")
    parser.add_argument("--n-qubits-min",  type=int, default=4,
                        help="Minimum qubit count (default: 4).")
    parser.add_argument("--n-qubits-max",  type=int, default=14,
                        help="Maximum qubit count (default: 14).")
    parser.add_argument("--seed",          type=int, default=42,
                        help="RNG seed for circuit generation (default: 42).")
    parser.add_argument("--no-classical",  action="store_true",
                        help="Skip classical baselines (RL only).")
    parser.add_argument("--no-prep",       action="store_true",
                        help="Skip Peaq+Cluster (preprocessing=True) run.")
    parser.add_argument("--output",        default=OUTPUT_CSV,
                        help=f"Output CSV path (default: {OUTPUT_CSV}).")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    print(f"Loading model: {RL_MODEL_PATH}")
    model = MaskablePPO.load(RL_MODEL_PATH)
    print("Model loaded.\n")

    rng = np.random.default_rng(args.seed)
    rows = []
    total = args.n_circuits

    for idx in range(total):
        n_qubits = int(rng.integers(args.n_qubits_min, args.n_qubits_max + 1))
        seed_tp  = int(rng.integers(0, 2**31))
        # Alternate evenly between low and mid entanglement
        ent_level = "low" if idx % 2 == 0 else "mid"

        qc_alg, qc_comp, circ_metrics = make_circuit_pair(n_qubits, rng, seed_tp,
                                                           entanglement=ent_level)

        print(f"[{idx+1:3d}/{total}] {n_qubits}q  alg={circ_metrics['n_gates_alg']}g"
              f"  comp={circ_metrics['n_gates_comp']}g"
              f"  2q={circ_metrics['n_2q_alg']}"
              f"  mean_dist={circ_metrics['mean_qubit_dist']:.2f}", flush=True)

        # ── MQT QCEC sanity check ──────────────────────────────────────────
        mqt_res = run_mqt_qcec(qc_alg, qc_comp)
        mqt_verified = mqt_res["is_equivalent"] is True
        print(f"         mqt_qcec:        {'✓' if mqt_verified else '✗'}"
              f"  ({mqt_res['result']})  t={mqt_res['total_wall_time']:.3f}s")

        if not mqt_verified:
            print(f"         SKIP: MQT QCEC did not confirm equivalence — circuit {idx} discarded.")
            continue

        circuit_meta = {
            "circuit_id":        idx,
            "entanglement_level": ent_level,
            "n_qubits":          n_qubits,
            "n_gates_alg":       circ_metrics["n_gates_alg"],
            "n_gates_comp":      circ_metrics["n_gates_comp"],
            "n_2q_alg":          circ_metrics["n_2q_alg"],
            "mean_qubit_dist":   round(circ_metrics["mean_qubit_dist"], 4),
            "max_qubit_dist":    circ_metrics["max_qubit_dist"],
            "cx_density":        round(circ_metrics["cx_density"], 4),
            "mqt_verified":      True,
        }

        def _row(method, preprocessing, res):
            return {**circuit_meta, "method": method,
                    "preprocessing": preprocessing, **res}

        rows.append(_row("mqt_qcec", False, mqt_res))

        # ── Peaq raw ──────────────────────────────────────────────────────
        res = run_rl(model, qc_alg, qc_comp, preprocessing=False)
        rows.append(_row("rl_s1525", False, res))
        status = "✓" if res["result"] == "solved" else f"✗ ({res['result']})"
        print(f"         Peaq raw:        {status}  peak={res['peak_dd_nodes']}  t={res['total_wall_time']:.3f}s")

        # ── Peaq + Cluster ─────────────────────────────────────────────────
        if not args.no_prep:
            res = run_rl(model, qc_alg, qc_comp, preprocessing=True)
            rows.append(_row("rl_s1525", True, res))
            status = "✓" if res["result"] in ("solved", "equivalent") else f"✗ ({res['result']})"
            print(f"         Peaq+Cluster:   {status}  peak={res['peak_dd_nodes']}  t={res['total_wall_time']:.3f}s")

        # ── Classical baselines ────────────────────────────────────────────
        if not args.no_classical:
            for m in CLASSICAL_METHODS:
                res = run_classical(m, qc_alg, qc_comp)
                rows.append(_row(m, False, res))
                status = "✓" if res["result"] == "solved" else f"✗ ({res['result']})"
                print(f"         {m:22s} {status}  peak={res['peak_dd_nodes']}  t={res['total_wall_time']:.3f}s")

    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)
    print(f"\nSaved {len(df)} rows → {args.output}")

    # ── Quick summary ──────────────────────────────────────────────────────
    print("\n=== Solve rates ===")
    for m in df["method"].unique():
        sub = df[df.method == m]
        solved = (sub.is_equivalent == True).sum()
        print(f"  {m} (prep={sub.preprocessing.iloc[0]}): {solved}/{len(sub)} = {solved/len(sub)*100:.1f}%")

    print("\n=== Mean peak DD (solved) ===")
    for m in df["method"].unique():
        sub = df[(df.method == m) & (df.is_equivalent == True)]
        if len(sub) > 0:
            print(f"  {m}: {sub.peak_dd_nodes.mean():.1f} ± {sub.peak_dd_nodes.std():.1f}")


if __name__ == "__main__":
    mp.set_start_method("fork", force=True)
    main()
