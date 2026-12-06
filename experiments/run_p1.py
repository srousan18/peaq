"""
experiments/run_p1.py
=====================
P1 benchmark runner — uses the pre-downloaded MQT Bench QASM circuits
from circuits/alg/ and circuits/compiled/ for all 10 families.

For each (family, n_qubits) cell:
  - Loads the circuit pair from QASM files (1 instance, the real benchmark circuit)
  - Runs all 9 methods: 5 RL seeds + 3 classical + MQT QCEC
  - With and without cluster preprocessing
  - Saves incremental CSV to results/p1_results.csv (resumes if interrupted)

Qubit range: 2-20 for most families; 2-16 for qftentangled.
Note: qftentangled 14-16q circuits are non-equivalent (confirmed by MQT QCEC);
      these rows are kept in the CSV but excluded from equivalence analysis.

Run:
    .venv/bin/python experiments/run_p1.py
    .venv/bin/python experiments/run_p1.py --families qaoa qnn --no-prep
    .venv/bin/python experiments/run_p1.py --methods rl_s1525 qcec_lookahead
"""

import argparse
import os
import sys
import time

import pandas as pd
from qiskit import QuantumCircuit
from sb3_contrib import MaskablePPO

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

from identity_keeper_env import IdentityKeeperEnv
from functional_cluster_profiler import preprocess_functional_clusters

# ── Configuration ──────────────────────────────────────────────────────────────

OUTPUT_CSV  = os.path.join(_REPO, "results", "p1_results.csv")
CIRCUITS_ALG  = os.path.join(_REPO, "circuits", "alg")
CIRCUITS_COMP = os.path.join(_REPO, "circuits", "compiled")

RL_MODELS = {
    "rl_s1525": "ppo_identity_keeper_v4_general_1525",
    "rl_s2024": "ppo_identity_keeper_v4_general_s2024",
    "rl_s7777": "ppo_identity_keeper_v4_general_s7777",
    "rl_s314":  "ppo_identity_keeper_v4_general_s314",
    "rl_s9999": "ppo_identity_keeper_v4_general_s9999",
}
CLASSICAL_METHODS = ["qcec_naive", "qcec_proportional", "qcec_lookahead"]

# Qubit ranges that match the existing benchmark / MQT Bench download
BENCHMARKS = {
    "dj":           range(2, 21),
    "ghz":          range(2, 21),
    "qnn":          range(2, 21),
    "wstate":       range(2, 21),
    "qaoa":         range(2, 20),
    "bv":           range(2, 21),
    "graphstate":   range(3, 21),
    "qftentangled": range(2, 17),
    "vqe_su2":      range(2, 21),
    "vqe_real_amp": range(2, 21),
}

RL_MAX_STEPS  = 3000
CLS_MAX_STEPS = 10000
MQT_TIMEOUT   = 60

# ── Circuit loading ────────────────────────────────────────────────────────────

def load_qasm_pair(family: str, n_qubits: int):
    alg  = os.path.join(CIRCUITS_ALG,  f"{family}_{n_qubits}q.qasm")
    comp = os.path.join(CIRCUITS_COMP, f"{family}_{n_qubits}q.qasm")
    if not os.path.exists(alg) or not os.path.exists(comp):
        return None, None
    return QuantumCircuit.from_qasm_file(alg), QuantumCircuit.from_qasm_file(comp)

# ── Run helpers ────────────────────────────────────────────────────────────────

def run_rl(model, qc1: QuantumCircuit, qc2: QuantumCircuit, max_steps: int) -> dict:
    env = IdentityKeeperEnv(qc1, qc2, max_action_slots=20, max_steps=max_steps)
    obs, _ = env.reset()
    done = False
    steps = 0
    total_reward = 0.0
    infer_time = env_time = 0.0
    t_total = time.time()

    while not done:
        masks = env.action_masks()
        t0 = time.time()
        action, _ = model.predict(obs, action_masks=masks, deterministic=True)
        infer_time += time.time() - t0
        t1 = time.time()
        obs, reward, terminated, truncated, info = env.step(action)
        env_time += time.time() - t1
        done = terminated or truncated
        total_reward += reward
        steps += 1

    env.close()
    return {
        "result":          info.get("result", "unknown"),
        "is_equivalent":   info.get("is_equivalent", None),
        "peak_dd_nodes":   info.get("max_nodes_peak", 0),
        "total_steps":     steps,
        "total_reward":    round(total_reward, 4),
        "total_wall_time": round(time.time() - t_total, 6),
        "infer_time":      round(infer_time, 6),
        "env_time":        round(env_time, 6),
    }


def run_classical(scheme: str, qc1: QuantumCircuit, qc2: QuantumCircuit, max_steps: int) -> dict:
    env = IdentityKeeperEnv(qc1, qc2, max_action_slots=20, max_steps=max_steps)
    obs, _ = env.reset()
    done = False
    steps = 0
    env_time = 0.0
    t_total = time.time()
    static_size1 = static_size2 = static_gateRatio = 1

    if scheme == "qcec_proportional":
        static_size1 = len(env.board_left.dag.op_nodes())
        static_size2 = len(env.board_right.dag.op_nodes())
        if static_size1 > 0 and static_size2 > 0:
            mini = min(static_size1, static_size2)
            maxi = max(static_size1, static_size2)
            static_gateRatio = max((maxi + (mini // 2)) // mini, 1)

    while not done:
        masks = env.action_masks()
        vl = sum(masks[:env.board_width])
        vr = sum(masks[env.board_width:])
        action = None

        if scheme == "qcec_naive":
            if steps % 2 == 0 and vl > 0:
                action = 0
            elif vr > 0:
                action = env.board_width
            elif vl > 0:
                action = 0

        elif scheme == "qcec_proportional":
            cycle = static_gateRatio + 1
            if vl > 0 and vr > 0:
                if static_size1 >= static_size2:
                    action = 0 if steps % cycle < static_gateRatio else env.board_width
                else:
                    action = env.board_width if steps % cycle < static_gateRatio else 0
            elif vl > 0:
                action = 0
            elif vr > 0:
                action = env.board_width

        elif scheme == "qcec_lookahead":
            if vl == 0 and vr > 0:
                action = env.board_width
            elif vr == 0 and vl > 0:
                action = 0
            elif vl > 0 and vr > 0:
                g_l = env.valid_left[0]
                qi_l = [env.board_left.qubit_to_index[q] for q in g_l.qargs]
                op_l = env.keeper._get_gate_dd(g_l.op, qi_l)
                dd_l = env.keeper.dd_package.matrix_multiply(op_l, env.keeper.current_dd)
                env.keeper.dd_package.inc_ref_mat(dd_l)
                sz_l = dd_l.size
                if callable(sz_l): sz_l = sz_l()

                g_r = env.valid_right[0]
                qi_r = [env.board_right.qubit_to_index[q] for q in g_r.qargs]
                op_r = env.keeper._get_gate_dd(g_r.op, qi_r)
                op_inv = env.keeper.dd_package.conjugate_transpose(op_r)
                env.keeper.dd_package.inc_ref_mat(op_inv)
                dd_r = env.keeper.dd_package.matrix_multiply(env.keeper.current_dd, op_inv)
                env.keeper.dd_package.inc_ref_mat(dd_r)
                sz_r = dd_r.size
                if callable(sz_r): sz_r = sz_r()

                env.keeper.dd_package.dec_ref_mat(dd_l)
                env.keeper.dd_package.dec_ref_mat(dd_r)
                env.keeper.dd_package.dec_ref_mat(op_inv)
                if len(g_l.op.params) > 0:
                    env.keeper.dd_package.dec_ref_mat(op_l)
                if len(g_r.op.params) > 0:
                    env.keeper.dd_package.dec_ref_mat(op_r)

                action = 0 if sz_l <= sz_r else env.board_width

        if action is None:
            if vl > 0: action = 0
            elif vr > 0: action = env.board_width
            else: break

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
        "total_wall_time": round(time.time() - t_total, 6),
        "infer_time":      None,
        "env_time":        round(env_time, 6),
    }


def run_mqt(qc1: QuantumCircuit, qc2: QuantumCircuit, timeout: float) -> dict:
    try:
        import mqt.qcec as qcec
    except ImportError:
        return _empty_metrics("error: mqt.qcec not installed")
    _EQUIV = {"equivalent", "equivalent_up_to_global_phase"}
    t0 = time.time()
    try:
        res = qcec.verify(qc1, qc2, timeout=timeout)
        wall = time.time() - t0
        verdict = str(res.equivalence).split(".")[-1].lower()
        is_equiv = verdict in _EQUIV
        return {
            "result":          "equivalent" if is_equiv else verdict,
            "is_equivalent":   is_equiv,
            "peak_dd_nodes":   None,
            "total_steps":     None,
            "total_reward":    None,
            "total_wall_time": round(wall, 6),
            "infer_time":      None,
            "env_time":        None,
        }
    except Exception as e:
        return _empty_metrics(f"error: {e}", wall=time.time() - t0)


def _empty_metrics(result, wall=None):
    return {"result": result, "is_equivalent": None, "peak_dd_nodes": None,
            "total_steps": None, "total_reward": None,
            "total_wall_time": wall, "infer_time": None, "env_time": None}

# ── Preprocessing ──────────────────────────────────────────────────────────────

def apply_preprocessing(qc1, qc2):
    t0 = time.time()
    try:
        r = preprocess_functional_clusters(qc1, qc2)
    except Exception as e:
        return qc1, qc2, {"prep_time": 0.0, "fully_verified": False,
                           "gates_saved_qc1": 0, "gates_saved_qc2": 0}
    return (
        r["reduced_qc1"], r["reduced_qc2"],
        {
            "prep_time":       round(time.time() - t0, 6),
            "fully_verified":  r["fully_verified"],
            "gates_saved_qc1": r["gates_saved_qc1"],
            "gates_saved_qc2": r["gates_saved_qc2"],
        },
    )

# ── Row builder ───────────────────────────────────────────────────────────────

def build_row(family, n_qubits, method, preprocessing, metrics, prep_meta=None):
    row = {
        "family":           family,
        "n_qubits":         n_qubits,
        "method":           method,
        "preprocessing":    preprocessing,
        "result":           metrics["result"],
        "is_equivalent":    metrics["is_equivalent"],
        "peak_dd_nodes":    metrics["peak_dd_nodes"],
        "total_steps":      metrics["total_steps"],
        "total_reward":     metrics["total_reward"],
        "total_wall_time":  metrics["total_wall_time"],
        "infer_time":       metrics["infer_time"],
        "env_time":         metrics["env_time"],
        "prep_time":                None,
        "fully_verified_by_prep":   False,
        "gates_saved_qc1":          None,
        "gates_saved_qc2":          None,
    }
    if prep_meta:
        row["prep_time"]              = prep_meta.get("prep_time")
        row["fully_verified_by_prep"] = prep_meta.get("fully_verified", False)
        row["gates_saved_qc1"]        = prep_meta.get("gates_saved_qc1")
        row["gates_saved_qc2"]        = prep_meta.get("gates_saved_qc2")
    return row

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", nargs="+", default=list(BENCHMARKS.keys()))
    parser.add_argument("--qubits", nargs="+", type=int, default=None)
    parser.add_argument("--no-prep", action="store_true", help="Skip preprocessing mode")
    parser.add_argument("--no-mqt",  action="store_true", help="Skip MQT QCEC")
    parser.add_argument("--methods", nargs="+", default=None)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    # Resume: load existing rows
    done_keys = set()
    if os.path.exists(OUTPUT_CSV):
        existing = pd.read_csv(OUTPUT_CSV)
        for _, r in existing.iterrows():
            done_keys.add((r["family"], int(r["n_qubits"]), r["method"], str(r["preprocessing"])))
        print(f"Resuming: {len(done_keys)} rows already done")

    # Determine methods
    all_methods = args.methods or (
        list(RL_MODELS.keys()) + CLASSICAL_METHODS +
        ([] if args.no_mqt else ["mqt_qcec"])
    )
    preprocessing_modes = [False] if args.no_prep else [False, True]

    # Load RL models
    rl_keys = [m for m in all_methods if m in RL_MODELS]
    loaded_models = {}
    for key in rl_keys:
        path = os.path.join(_REPO, RL_MODELS[key])
        print(f"Loading {key} ...", flush=True)
        loaded_models[key] = MaskablePPO.load(path, device="cpu")
    print(f"Loaded {len(loaded_models)} RL models.\n")

    new_rows = []

    def flush(force=False):
        nonlocal new_rows
        if len(new_rows) >= 10 or (force and new_rows):
            df = pd.DataFrame(new_rows)
            hdr = not os.path.exists(OUTPUT_CSV)
            df.to_csv(OUTPUT_CSV, mode="a", header=hdr, index=False)
            new_rows = []

    for family in args.families:
        qrange = args.qubits if args.qubits else list(BENCHMARKS.get(family, range(2, 21)))
        print(f"\n{'='*55}")
        print(f"  {family}  ({min(qrange)}-{max(qrange)}q)")
        print(f"{'='*55}")

        for n_q in qrange:
            qc_alg, qc_comp = load_qasm_pair(family, n_q)
            if qc_alg is None:
                print(f"  {n_q}q SKIP (QASM missing)")
                continue

            print(f"  {n_q}q ({qc_alg.size()}/{qc_comp.size()})  ", end="", flush=True)

            for prep in preprocessing_modes:
                # Build (possibly reduced) circuits once per prep mode
                if prep:
                    qc1_run, qc2_run, prep_meta = apply_preprocessing(qc_alg, qc_comp)
                else:
                    qc1_run, qc2_run, prep_meta = qc_alg, qc_comp, None

                for method in all_methods:
                    key = (family, n_q, method, str(prep))
                    if key in done_keys:
                        print(".", end="", flush=True)
                        continue

                    # Fully verified by preprocessing — no DD needed
                    if prep and prep_meta and prep_meta.get("fully_verified") and method != "mqt_qcec":
                        metrics = _empty_metrics("equivalent")
                        metrics["result"] = "equivalent"
                        metrics["is_equivalent"] = True
                        metrics["peak_dd_nodes"] = 0
                        metrics["total_steps"] = 0
                        metrics["total_wall_time"] = 0.0
                    elif method in loaded_models:
                        metrics = run_rl(loaded_models[method], qc1_run, qc2_run, RL_MAX_STEPS)
                    elif method in CLASSICAL_METHODS:
                        metrics = run_classical(method, qc1_run, qc2_run, CLS_MAX_STEPS)
                    elif method == "mqt_qcec":
                        metrics = run_mqt(qc_alg, qc_comp, MQT_TIMEOUT)
                    else:
                        continue

                    ok = "✓" if metrics.get("is_equivalent") else "✗"
                    print(f"{ok}", end="", flush=True)

                    new_rows.append(build_row(family, n_q, method, prep, metrics, prep_meta))
                    done_keys.add(key)
                    flush()

            print()  # newline after all methods for this qubit size

    flush(force=True)
    print(f"\nDone. {OUTPUT_CSV}")

    # Quick summary
    df = pd.read_csv(OUTPUT_CSV)
    df["solved"] = df["is_equivalent"] == True
    raw = df[df.preprocessing == False]
    print("\n=== Solve rate (raw, all families) ===")
    sr = raw.groupby("method").agg(n=("solved","count"), s=("solved","sum"))
    sr["rate"] = (sr.s / sr.n * 100).round(1)
    print(sr.sort_values("rate", ascending=False).to_string())
    print("\n=== Mean peak DD (raw, solved only) ===")
    print(raw[raw.solved].groupby("method")["peak_dd_nodes"].mean().round(1)
          .sort_values().to_string())


if __name__ == "__main__":
    main()
