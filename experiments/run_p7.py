"""
experiments/run_p7.py
=====================
P7 — Zero-shot extrapolation to 21–30q circuits.

Tests whether models trained on 2–20q generalise to larger circuits
without any retraining.  Classical methods are included as a reference
to show where they break down.

Methods run:
  rl_s1525              — best RL seed (raw, no preprocessing)
  rl_s1525 + prep       — RL with cluster preprocessing
  qcec_naive            — classical alternating baseline
  qcec_lookahead        — strongest classical baseline

Classical methods run inside a child process with a wall-clock timeout
so DD explosions cannot hang the script.

Output: results/p7_results.csv  (same schema as p1_results.csv)

Run:
    .venv/bin/python experiments/run_p7.py
    .venv/bin/python experiments/run_p7.py --families qaoa bv
    .venv/bin/python experiments/run_p7.py --qubits 22 25 28 30
    .venv/bin/python experiments/run_p7.py --no-classical
"""

import argparse
import multiprocessing as mp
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

OUTPUT_CSV    = os.path.join(_REPO, "results", "p7_results.csv")
CIRCUITS_ALG  = os.path.join(_REPO, "circuits", "alg")
CIRCUITS_COMP = os.path.join(_REPO, "circuits", "compiled")

RL_MODEL_KEY  = "rl_s1525"
RL_MODEL_PATH = "ppo_identity_keeper_v4_general_1525"

CLASSICAL_METHODS = ["qcec_naive", "qcec_lookahead"]

# Families with circuits at 21-30q
BENCHMARKS = {
    "dj":           range(21, 31),
    "ghz":          range(21, 31),
    "qnn":          range(21, 31),
    "wstate":       range(21, 31),
    "qaoa":         range(21, 31),
    "bv":           range(21, 31),
    "graphstate":   range(21, 31),
    "vqe_su2":      range(21, 31),
    "vqe_real_amp": range(21, 31),
}

RL_MAX_STEPS  = 5000    # more steps for larger circuits (P1 used 3000)
CLS_TIMEOUT   = 120     # seconds per classical run before killing

# ── Circuit loading ────────────────────────────────────────────────────────────

def load_qasm_pair(family: str, n_qubits: int):
    alg  = os.path.join(CIRCUITS_ALG,  f"{family}_{n_qubits}q.qasm")
    comp = os.path.join(CIRCUITS_COMP, f"{family}_{n_qubits}q.qasm")
    if not os.path.exists(alg) or not os.path.exists(comp):
        return None, None
    return QuantumCircuit.from_qasm_file(alg), QuantumCircuit.from_qasm_file(comp)

# ── RL runner (no timeout needed — pure Python, bounded by max_steps) ─────────

def run_rl(model, qc1: QuantumCircuit, qc2: QuantumCircuit) -> dict:
    env = IdentityKeeperEnv(qc1, qc2, max_action_slots=20, max_steps=RL_MAX_STEPS)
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

# ── Classical runner + forkserver timeout (kills DD C++ extension safely) ─────

def _run_classical_inner(scheme: str, qc1: QuantumCircuit, qc2: QuantumCircuit) -> dict:
    env = IdentityKeeperEnv(qc1, qc2, max_action_slots=20, max_steps=50000)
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


def _child_worker(fn, args, q):
    try:
        q.put(fn(*args))
    except Exception as e:
        q.put({"result": f"error:{e}", "is_equivalent": None, "peak_dd_nodes": None,
               "total_steps": None, "total_reward": None, "total_wall_time": None,
               "infer_time": None, "env_time": None})


def run_classical_with_timeout(scheme, qc1, qc2, timeout=CLS_TIMEOUT) -> dict:
    ctx = mp.get_context("forkserver")
    q = ctx.Queue()
    t0 = time.time()
    p = ctx.Process(target=_child_worker, args=(_run_classical_inner, (scheme, qc1, qc2), q),
                    daemon=True)
    p.start()
    p.join(timeout=timeout)
    wall = time.time() - t0

    if p.is_alive():
        p.terminate()
        p.join(3)
        if p.is_alive():
            p.kill()
        return {"result": "timeout", "is_equivalent": False, "peak_dd_nodes": None,
                "total_steps": None, "total_reward": None,
                "total_wall_time": round(wall, 6),
                "infer_time": None, "env_time": None}
    try:
        return q.get_nowait()
    except Exception:
        return {"result": "error:no_result", "is_equivalent": None, "peak_dd_nodes": None,
                "total_steps": None, "total_reward": None,
                "total_wall_time": round(wall, 6),
                "infer_time": None, "env_time": None}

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
        "family":                   family,
        "n_qubits":                 n_qubits,
        "method":                   method,
        "preprocessing":            preprocessing,
        "result":                   metrics["result"],
        "is_equivalent":            metrics["is_equivalent"],
        "peak_dd_nodes":            metrics["peak_dd_nodes"],
        "total_steps":              metrics["total_steps"],
        "total_reward":             metrics["total_reward"],
        "total_wall_time":          metrics["total_wall_time"],
        "infer_time":               metrics["infer_time"],
        "env_time":                 metrics["env_time"],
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
    parser.add_argument("--qubits",   nargs="+", type=int, default=None)
    parser.add_argument("--no-classical", action="store_true",
                        help="Skip classical methods (RL only)")
    parser.add_argument("--no-prep", action="store_true",
                        help="Skip preprocessing mode")
    parser.add_argument("--timeout", type=int, default=CLS_TIMEOUT,
                        help=f"Classical method wall-clock timeout in seconds (default {CLS_TIMEOUT})")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    # Resume support
    done_keys = set()
    if os.path.exists(OUTPUT_CSV):
        existing = pd.read_csv(OUTPUT_CSV)
        for _, r in existing.iterrows():
            done_keys.add((r["family"], int(r["n_qubits"]), r["method"], str(r["preprocessing"])))
        print(f"Resuming: {len(done_keys)} rows already done")

    print(f"Loading {RL_MODEL_KEY} ...", flush=True)
    model_path = os.path.join(_REPO, RL_MODEL_PATH)
    model = MaskablePPO.load(model_path, device="cpu")
    print("Model loaded.\n")

    classical = [] if args.no_classical else CLASSICAL_METHODS
    preprocessing_modes = [False] if args.no_prep else [False, True]
    # Classical always runs without preprocessing (they don't benefit and we only
    # have prep data for rl_s1525 anyway)
    new_rows = []

    def flush(force=False):
        nonlocal new_rows
        if len(new_rows) >= 5 or (force and new_rows):
            df = pd.DataFrame(new_rows)
            hdr = not os.path.exists(OUTPUT_CSV)
            df.to_csv(OUTPUT_CSV, mode="a", header=hdr, index=False)
            new_rows = []

    for family in args.families:
        if family not in BENCHMARKS:
            print(f"WARNING: {family} not in P7 benchmark list, skipping")
            continue
        qrange = args.qubits or list(BENCHMARKS[family])
        print(f"\n{'='*60}")
        print(f"  {family}  ({min(qrange)}–{max(qrange)}q)  [P7 extrapolation]")
        print(f"{'='*60}")

        for n_q in qrange:
            qc_alg, qc_comp = load_qasm_pair(family, n_q)
            if qc_alg is None:
                print(f"  {n_q}q SKIP (QASM missing)")
                continue

            print(f"  {n_q}q ({qc_alg.size()}/{qc_comp.size()} gates)  ", end="", flush=True)

            # ── RL runs (raw and with preprocessing) ────────────────────────
            for prep in preprocessing_modes:
                if prep:
                    qc1_run, qc2_run, prep_meta = apply_preprocessing(qc_alg, qc_comp)
                else:
                    qc1_run, qc2_run, prep_meta = qc_alg, qc_comp, None

                key = (family, n_q, RL_MODEL_KEY, str(prep))
                if key in done_keys:
                    print(".", end="", flush=True)
                else:
                    if prep and prep_meta and prep_meta.get("fully_verified"):
                        metrics = {
                            "result": "equivalent", "is_equivalent": True,
                            "peak_dd_nodes": 0, "total_steps": 0, "total_reward": 0.0,
                            "total_wall_time": 0.0, "infer_time": 0.0, "env_time": 0.0,
                        }
                    else:
                        metrics = run_rl(model, qc1_run, qc2_run)

                    ok = "✓" if metrics.get("is_equivalent") else "✗"
                    tag = "P" if prep else "R"   # P=prep, R=raw
                    print(f"{tag}{ok}", end="", flush=True)
                    new_rows.append(build_row(family, n_q, RL_MODEL_KEY, prep, metrics, prep_meta))
                    done_keys.add(key)
                    flush()

            # ── Classical runs (no preprocessing, with timeout) ────────────
            for method in classical:
                key = (family, n_q, method, "False")
                if key in done_keys:
                    print(".", end="", flush=True)
                    continue

                metrics = run_classical_with_timeout(method, qc_alg, qc_comp, timeout=args.timeout)
                ok = "T" if metrics["result"] == "timeout" else ("✓" if metrics.get("is_equivalent") else "✗")
                print(f"{ok}", end="", flush=True)
                new_rows.append(build_row(family, n_q, method, False, metrics))
                done_keys.add(key)
                flush()

            print()

    flush(force=True)
    print(f"\nDone. Results: {OUTPUT_CSV}")

    if os.path.exists(OUTPUT_CSV):
        df = pd.read_csv(OUTPUT_CSV)
        df["solved"] = df["is_equivalent"] == True
        print("\n=== P7 solve rate (raw RL, no prep) ===")
        raw_rl = df[(df.method == RL_MODEL_KEY) & (df.preprocessing == False)]
        sr = raw_rl.groupby("family")["solved"].agg(["sum","count"])
        sr["rate"] = (sr["sum"] / sr["count"] * 100).round(1)
        print(sr.to_string())
        print("\n=== P7 solve rate (RL + prep) ===")
        prep_rl = df[(df.method == RL_MODEL_KEY) & (df.preprocessing == True)]
        sr2 = prep_rl.groupby("family")["solved"].agg(["sum","count"])
        sr2["rate"] = (sr2["sum"] / sr2["count"] * 100).round(1)
        print(sr2.to_string())
        print("\n=== Classical timeouts (120s) ===")
        for m in classical:
            sub = df[df.method == m]
            if len(sub):
                to = (sub.result == "timeout").sum()
                print(f"  {m}: {to}/{len(sub)} timeouts")


if __name__ == "__main__":
    main()
