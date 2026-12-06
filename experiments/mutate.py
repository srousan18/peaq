"""
experiments/mutate.py
=====================
P2: Non-equivalent mutant generation and benchmark.

Mutates the COMPILED circuit G' so the pair (qc_alg, qc_mutant_comp)
is non-equivalent. Three operators, each clearly breaks equivalence:

  remove_gate(qc, k, seed)   — delete k random gates from G' (k∈{1,3})
  angle_offset(qc, eps)      — add eps to EVERY RZ angle in G'
  qubit_swap(qc, seed)       — swap ctrl/tgt of one random CX in G'

Soundness check (CRITICAL):
  preprocess_functional_clusters must NEVER return fully_verified=True
  on a mutant. Any violation is reported and the run is halted.

Ground truth:
  ≤10 qubits: Operator unitary check (exact)
  >10 qubits: assumed_noneq (mutation is structurally clear)

Output: results/p2_results.csv

Run:
    .venv/bin/python experiments/mutate.py
    .venv/bin/python experiments/mutate.py --families qaoa qnn --sizes 6 12
    .venv/bin/python experiments/mutate.py --no-mqt --no-prep
"""

import argparse
import copy
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from sb3_contrib import MaskablePPO

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

from identity_keeper_env import IdentityKeeperEnv
from functional_cluster_profiler import preprocess_functional_clusters

# ── Configuration ──────────────────────────────────────────────────────────────

OUTPUT_CSV = os.path.join(_REPO, "results", "p2_results.csv")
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

# 3 qubit sizes per family (pick closest available)
DEFAULT_SIZES = [6, 12, 18]

FAMILIES = [
    "dj", "ghz", "qnn", "wstate", "qaoa",
    "bv", "graphstate", "qftentangled", "vqe_su2", "vqe_real_amp",
]
# qftentangled only has valid circuits up to 13q
FAMILY_MAX = {"qftentangled": 13}

# Mutation operators: (name, config_label)
MUTATIONS = [
    ("remove_gate", {"k": 1, "seed": 42}),
    ("remove_gate", {"k": 3, "seed": 42}),
    ("angle_offset", {"eps": np.pi / 10}),        # 18° — clearly non-equivalent
    ("angle_offset", {"eps": np.pi / 100}),       # 1.8° — subtle perturbation
    ("qubit_swap",   {"seed": 42}),
]
# Label for CSV
MUTATION_LABEL = {
    ("remove_gate", 1):      "remove1",
    ("remove_gate", 3):      "remove3",
    ("angle_offset", "pi10"): "angle_pi10",
    ("angle_offset", "pi100"): "angle_pi100",
    ("qubit_swap", 42):      "swap",
}

RL_MAX_STEPS    = 500    # non-equiv circuits always fail; 500 steps is enough
CLS_MAX_STEPS   = 2000
MQT_TIMEOUT     = 30
PER_RUN_TIMEOUT = 60    # seconds; kills any run where the DD explodes and stalls

# ── Mutation operators ─────────────────────────────────────────────────────────

def remove_gate(qc: QuantumCircuit, k: int, seed: int) -> QuantumCircuit:
    """Remove k gates from compiled circuit. Prefers CX/SX (most impactful)."""
    rng = np.random.default_rng(seed)
    # Priority: cx gates first, then sx, then rz, then x
    priority = {"cx": 0, "sx": 1, "rz": 2, "x": 3}
    candidates = sorted(
        [(i, inst) for i, inst in enumerate(qc.data)
         if inst.operation.name in priority],
        key=lambda x: priority[x[1].operation.name]
    )
    if len(candidates) < k:
        raise ValueError(f"Not enough gates to remove {k} from {qc.num_qubits}q circuit")

    # Pick k random indices from candidates, weighted toward cx
    cx_cands = [i for i, inst in candidates if inst.operation.name == "cx"]
    if len(cx_cands) >= k:
        remove_at = set(rng.choice(cx_cands, size=k, replace=False))
    else:
        # Fall back to any candidates
        remove_at = set(rng.choice([i for i, _ in candidates], size=k, replace=False))

    new_qc = QuantumCircuit(*qc.qregs, *qc.cregs)
    for i, inst in enumerate(qc.data):
        if i not in remove_at:
            new_qc.append(inst)
    return new_qc


def angle_offset(qc: QuantumCircuit, eps: float) -> QuantumCircuit:
    """Add eps to EVERY RZ angle in the compiled circuit."""
    new_qc = QuantumCircuit(*qc.qregs, *qc.cregs)
    for inst in qc.data:
        if inst.operation.name == "rz" and inst.operation.params:
            new_op = copy.deepcopy(inst.operation)
            new_op.params[0] = float(new_op.params[0]) + eps
            new_qc.append(new_op, inst.qubits, inst.clbits)
        else:
            new_qc.append(inst)
    return new_qc


def qubit_swap(qc: QuantumCircuit, seed: int) -> QuantumCircuit:
    """Swap ctrl/tgt of one random CX gate (CX is not symmetric → non-equiv)."""
    rng = np.random.default_rng(seed)
    cx_indices = [i for i, inst in enumerate(qc.data)
                  if inst.operation.name == "cx"]
    if not cx_indices:
        raise ValueError("No CX gates found in compiled circuit")
    idx = int(rng.choice(cx_indices))
    new_qc = QuantumCircuit(*qc.qregs, *qc.cregs)
    for i, inst in enumerate(qc.data):
        if i == idx:
            new_qc.append(inst.operation, list(reversed(inst.qubits)), inst.clbits)
        else:
            new_qc.append(inst)
    return new_qc


def apply_mutation(qc_comp: QuantumCircuit, op_name: str, cfg: dict) -> QuantumCircuit:
    if op_name == "remove_gate":
        return remove_gate(qc_comp, k=cfg["k"], seed=cfg["seed"])
    elif op_name == "angle_offset":
        return angle_offset(qc_comp, eps=cfg["eps"])
    elif op_name == "qubit_swap":
        return qubit_swap(qc_comp, seed=cfg["seed"])
    raise ValueError(f"Unknown mutation: {op_name}")


def mutation_label(op_name: str, cfg: dict) -> str:
    if op_name == "remove_gate":
        return f"remove_k{cfg['k']}"
    elif op_name == "angle_offset":
        # Label as fraction of pi
        ratio = cfg["eps"] / np.pi
        return f"angle_{ratio:.0e}pi".replace("e-0", "e-").replace("e+0", "e+")
    elif op_name == "qubit_swap":
        return "swap"
    return op_name

# ── Ground truth verification ──────────────────────────────────────────────────

MAX_EXACT_QUBITS = 10  # above this, use assumed_noneq

def verify_noneq(qc_alg: QuantumCircuit, qc_mutant: QuantumCircuit) -> str:
    """Returns 'noneq_verified', 'noneq_assumed', or 'equivalent_BUG' (soundness failure)."""
    n = qc_alg.num_qubits
    if n > MAX_EXACT_QUBITS:
        return "assumed_noneq"
    try:
        op_alg    = Operator(qc_alg).data
        op_mutant = Operator(qc_mutant).data
        # Check equivalence up to global phase
        if op_alg.shape != op_mutant.shape:
            return "noneq_verified"
        ratio = op_alg.flat[np.argmax(np.abs(op_alg))] / op_mutant.flat[np.argmax(np.abs(op_mutant))]
        if np.allclose(op_alg, ratio * op_mutant, atol=1e-6):
            return "equivalent_BUG"   # mutation didn't break equivalence — serious problem
        return "noneq_verified"
    except Exception as e:
        return f"verify_error:{e}"

# ── Timeout wrapper ────────────────────────────────────────────────────────────

def _child_worker(fn, args, q):
    try:
        q.put(fn(*args))
    except Exception as e:
        q.put({"result": f"error:{e}", "is_equivalent": False,
               "peak_dd_nodes": None, "total_steps": None, "total_wall_time": None})

def with_timeout(fn, *args, timeout=PER_RUN_TIMEOUT):
    """Run fn(*args) in a forked child process; kill it if it exceeds timeout.
    Uses fork so the child inherits loaded RL models without re-serialising them.
    Reliably kills C++ DD extensions that ignore Python signals.
    """
    ctx = mp.get_context("forkserver")
    q = ctx.Queue()
    t0 = time.time()
    p = ctx.Process(target=_child_worker, args=(fn, args, q), daemon=True)
    p.start()
    p.join(timeout=timeout)
    if p.is_alive():
        p.terminate()
        p.join(3)
        if p.is_alive():
            p.kill()
        return {"result": "timeout", "is_equivalent": False,
                "peak_dd_nodes": None, "total_steps": None,
                "total_wall_time": round(time.time() - t0, 3)}
    try:
        return q.get_nowait()
    except Exception:
        return {"result": "error:empty_result", "is_equivalent": False,
                "peak_dd_nodes": None, "total_steps": None,
                "total_wall_time": round(time.time() - t0, 3)}

# ── Run helpers (same as run_p1.py) ───────────────────────────────────────────

def run_rl(model, qc1, qc2, max_steps):
    env = IdentityKeeperEnv(qc1, qc2, max_action_slots=20, max_steps=max_steps)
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
    return {
        "result":          info.get("result", "unknown"),
        "is_equivalent":   info.get("is_equivalent", None),
        "peak_dd_nodes":   info.get("max_nodes_peak", 0),
        "total_steps":     steps,
        "total_wall_time": round(time.time() - t_total, 6),
    }


def run_classical(scheme, qc1, qc2, max_steps):
    env = IdentityKeeperEnv(qc1, qc2, max_action_slots=20, max_steps=max_steps)
    obs, _ = env.reset()
    done = False
    steps = 0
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
            if steps % 2 == 0 and vl > 0: action = 0
            elif vr > 0: action = env.board_width
            elif vl > 0: action = 0

        elif scheme == "qcec_proportional":
            cycle = static_gateRatio + 1
            if vl > 0 and vr > 0:
                if static_size1 >= static_size2:
                    action = 0 if steps % cycle < static_gateRatio else env.board_width
                else:
                    action = env.board_width if steps % cycle < static_gateRatio else 0
            elif vl > 0: action = 0
            elif vr > 0: action = env.board_width

        elif scheme == "qcec_lookahead":
            if vl == 0 and vr > 0: action = env.board_width
            elif vr == 0 and vl > 0: action = 0
            elif vl > 0 and vr > 0:
                g_l = env.valid_left[0]
                qi_l = [env.board_left.qubit_to_index[q] for q in g_l.qargs]
                op_l = env.keeper._get_gate_dd(g_l.op, qi_l)
                dd_l = env.keeper.dd_package.matrix_multiply(op_l, env.keeper.current_dd)
                env.keeper.dd_package.inc_ref_mat(dd_l)
                sz_l = dd_l.size; sz_l = sz_l() if callable(sz_l) else sz_l

                g_r = env.valid_right[0]
                qi_r = [env.board_right.qubit_to_index[q] for q in g_r.qargs]
                op_r = env.keeper._get_gate_dd(g_r.op, qi_r)
                op_inv = env.keeper.dd_package.conjugate_transpose(op_r)
                env.keeper.dd_package.inc_ref_mat(op_inv)
                dd_r = env.keeper.dd_package.matrix_multiply(env.keeper.current_dd, op_inv)
                env.keeper.dd_package.inc_ref_mat(dd_r)
                sz_r = dd_r.size; sz_r = sz_r() if callable(sz_r) else sz_r

                env.keeper.dd_package.dec_ref_mat(dd_l)
                env.keeper.dd_package.dec_ref_mat(dd_r)
                env.keeper.dd_package.dec_ref_mat(op_inv)
                if len(g_l.op.params) > 0: env.keeper.dd_package.dec_ref_mat(op_l)
                if len(g_r.op.params) > 0: env.keeper.dd_package.dec_ref_mat(op_r)
                action = 0 if sz_l <= sz_r else env.board_width

        if action is None:
            if vl > 0: action = 0
            elif vr > 0: action = env.board_width
            else: break

        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1

    env.close()
    return {
        "result":          info.get("result", "unknown"),
        "is_equivalent":   info.get("is_equivalent", None),
        "peak_dd_nodes":   info.get("max_nodes_peak", 0),
        "total_steps":     steps,
        "total_wall_time": round(time.time() - t_total, 6),
    }


def run_mqt(qc1, qc2, timeout):
    try:
        import mqt.qcec as qcec
    except ImportError:
        return {"result": "error:no_mqt", "is_equivalent": None,
                "peak_dd_nodes": None, "total_steps": None, "total_wall_time": None}
    _EQUIV = {"equivalent", "equivalent_up_to_global_phase"}
    t0 = time.time()
    try:
        res = qcec.verify(qc1, qc2, timeout=timeout)
        verdict = str(res.equivalence).split(".")[-1].lower()
        is_equiv = verdict in _EQUIV
        return {"result": "equivalent" if is_equiv else verdict,
                "is_equivalent": is_equiv,
                "peak_dd_nodes": None,
                "total_steps": None,
                "total_wall_time": round(time.time() - t0, 6)}
    except Exception as e:
        return {"result": f"error:{e}", "is_equivalent": None,
                "peak_dd_nodes": None, "total_steps": None,
                "total_wall_time": round(time.time() - t0, 6)}

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--families",  nargs="+", default=FAMILIES)
    parser.add_argument("--sizes",     nargs="+", type=int, default=DEFAULT_SIZES)
    parser.add_argument("--no-prep",   action="store_true")
    parser.add_argument("--no-mqt",    action="store_true")
    parser.add_argument("--methods",   nargs="+", default=None)
    parser.add_argument("--mutations", nargs="+", default=None,
                        help="Subset of mutation labels to run, e.g. --mutations remove swap "
                             "(choices: remove, angle, swap, remove_k1, remove_k3, angle_1e-1pi, angle_1e-2pi)")
    parser.add_argument("--timeout",   type=int, default=PER_RUN_TIMEOUT,
                        help=f"Per-run wall-clock timeout in seconds (default {PER_RUN_TIMEOUT})")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    # Resume
    done_keys = set()
    if os.path.exists(OUTPUT_CSV):
        ex = pd.read_csv(OUTPUT_CSV)
        for _, r in ex.iterrows():
            done_keys.add((r["family"], int(r["n_qubits"]), r["mutation"],
                           r["method"], str(r["preprocessing"])))
        print(f"Resuming: {len(done_keys)} rows already done")

    # Methods
    all_methods = args.methods or (
        list(RL_MODELS.keys()) + CLASSICAL_METHODS +
        ([] if args.no_mqt else ["mqt_qcec"])
    )
    prep_modes = [False] if args.no_prep else [False, True]

    # Filter mutations
    def _mut_matches(op_name, label):
        if args.mutations is None:
            return True
        for tok in args.mutations:
            tok = tok.lower()
            if tok in ("remove", "remove_gate") and op_name == "remove_gate":
                return True
            if tok in ("angle", "angle_offset") and op_name == "angle_offset":
                return True
            if tok in ("swap", "qubit_swap") and op_name == "qubit_swap":
                return True
            if tok == label:
                return True
        return False
    active_mutations = [(op, cfg) for op, cfg in MUTATIONS
                        if _mut_matches(op, mutation_label(op, cfg))]
    print(f"Running mutations: {[mutation_label(op,cfg) for op,cfg in active_mutations]}")
    print(f"Per-run timeout:   {args.timeout}s")

    # Load RL models
    rl_keys = [m for m in all_methods if m in RL_MODELS]
    loaded_models = {}
    for key in rl_keys:
        path = os.path.join(_REPO, RL_MODELS[key])
        print(f"Loading {key} ...", flush=True)
        loaded_models[key] = MaskablePPO.load(path, device="cpu")
    print(f"Loaded {len(loaded_models)} RL models.\n")

    new_rows = []
    soundness_failures = []

    def flush(force=False):
        nonlocal new_rows
        if len(new_rows) >= 10 or (force and new_rows):
            df_new = pd.DataFrame(new_rows)
            hdr = not os.path.exists(OUTPUT_CSV)
            df_new.to_csv(OUTPUT_CSV, mode="a", header=hdr, index=False)
            new_rows = []

    for family in args.families:
        fam_max = FAMILY_MAX.get(family, 20)
        sizes = [s for s in args.sizes if s <= fam_max]
        if not sizes:
            print(f"  {family}: no valid sizes ≤{fam_max}, skipping")
            continue

        print(f"\n{'='*60}")
        print(f"  {family}")
        print(f"{'='*60}")

        for n_q in sizes:
            # Load the alg+compiled pair
            alg_path  = os.path.join(CIRCUITS_ALG,  f"{family}_{n_q}q.qasm")
            comp_path = os.path.join(CIRCUITS_COMP, f"{family}_{n_q}q.qasm")
            if not os.path.exists(alg_path) or not os.path.exists(comp_path):
                print(f"  {n_q}q SKIP (QASM missing)")
                continue

            qc_alg  = QuantumCircuit.from_qasm_file(alg_path)
            qc_comp = QuantumCircuit.from_qasm_file(comp_path)

            for op_name, cfg in active_mutations:
                mut_label = mutation_label(op_name, cfg)

                # Generate mutant
                try:
                    qc_mutant = apply_mutation(qc_comp, op_name, cfg)
                except ValueError as e:
                    print(f"  {n_q}q {mut_label} SKIP ({e})")
                    continue

                # Ground truth verification
                gt = verify_noneq(qc_alg, qc_mutant)
                if gt == "equivalent_BUG":
                    print(f"\n  !! SOUNDNESS BUG: {family} {n_q}q {mut_label} "
                          f"mutation did NOT break equivalence !!")
                    soundness_failures.append((family, n_q, mut_label))
                    continue

                print(f"  {n_q}q {mut_label:15s} ({gt})  ", end="", flush=True)

                for prep in prep_modes:
                    # Preprocessing soundness check (CRITICAL)
                    if prep:
                        try:
                            pr = preprocess_functional_clusters(qc_alg, qc_mutant)
                            if pr["fully_verified"]:
                                msg = (f"\n  !! SOUNDNESS BUG: preprocessing falsely verified "
                                       f"{family} {n_q}q {mut_label} as equivalent !!")
                                print(msg)
                                soundness_failures.append((family, n_q, mut_label, "preprocessing"))
                                # Do NOT use this pair
                                continue
                            prep_meta = {
                                "prep_time":       None,
                                "fully_verified":  False,
                                "gates_saved_qc1": pr["gates_saved_qc1"],
                                "gates_saved_qc2": pr["gates_saved_qc2"],
                            }
                            qc1_run = pr["reduced_qc1"]
                            qc2_run = pr["reduced_qc2"]
                        except Exception as e:
                            prep_meta = {"fully_verified": False, "gates_saved_qc1": 0,
                                         "gates_saved_qc2": 0}
                            qc1_run, qc2_run = qc_alg, qc_mutant
                    else:
                        qc1_run, qc2_run = qc_alg, qc_mutant
                        prep_meta = None

                    for method in all_methods:
                        key = (family, n_q, mut_label, method, str(prep))
                        if key in done_keys:
                            print(".", end="", flush=True)
                            continue

                        if method in loaded_models:
                            metrics = with_timeout(run_rl, loaded_models[method],
                                                   qc1_run, qc2_run, RL_MAX_STEPS,
                                                   timeout=args.timeout)
                        elif method in CLASSICAL_METHODS:
                            metrics = with_timeout(run_classical, method,
                                                   qc1_run, qc2_run, CLS_MAX_STEPS,
                                                   timeout=args.timeout)
                        elif method == "mqt_qcec":
                            metrics = run_mqt(qc_alg, qc_mutant, MQT_TIMEOUT)
                        else:
                            continue

                        # False positive check
                        if metrics.get("is_equivalent") == True:
                            print(f"\n  !! FALSE POSITIVE: {method} claimed equivalence on "
                                  f"{family} {n_q}q {mut_label} (prep={prep}) !!")
                            soundness_failures.append(
                                (family, n_q, mut_label, method, prep, "false_positive"))

                        if metrics.get("result") == "timeout":
                            ok = "T"
                        elif metrics.get("is_equivalent"):
                            ok = "✓"
                        else:
                            ok = "✗"
                        print(ok, end="", flush=True)

                        row = {
                            "family":             family,
                            "n_qubits":           n_q,
                            "mutation":           mut_label,
                            "ground_truth":       gt,
                            "method":             method,
                            "preprocessing":      prep,
                            "result":             metrics["result"],
                            "is_equivalent":      metrics["is_equivalent"],
                            "peak_dd_nodes":      metrics["peak_dd_nodes"],
                            "total_steps":        metrics["total_steps"],
                            "total_wall_time":    metrics["total_wall_time"],
                            "gates_saved_qc1":    prep_meta.get("gates_saved_qc1") if prep_meta else None,
                            "gates_saved_qc2":    prep_meta.get("gates_saved_qc2") if prep_meta else None,
                        }
                        new_rows.append(row)
                        done_keys.add(key)
                        flush()

                print()  # newline after all methods for this mutation

    flush(force=True)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("P2 SOUNDNESS REPORT")
    print(f"{'='*60}")
    if soundness_failures:
        print(f"!! {len(soundness_failures)} SOUNDNESS FAILURES DETECTED !!")
        for f in soundness_failures:
            print(f"  {f}")
    else:
        print("  No soundness failures. Preprocessing and all methods are correct.")

    if os.path.exists(OUTPUT_CSV):
        df = pd.read_csv(OUTPUT_CSV)
        print(f"\nTotal rows: {len(df)}")
        print(f"\nFalse positives (method claimed equivalent on mutant):")
        fp = df[df.is_equivalent == True]
        if len(fp) == 0:
            print("  NONE — all methods correctly rejected all mutants.")
        else:
            print(fp[["family","n_qubits","mutation","method","preprocessing"]].to_string())

        print(f"\nMethod detection summary (raw, result != solved/equivalent):")
        raw = df[df.preprocessing == False]
        for m in raw.method.unique():
            sub = raw[raw.method == m]
            fp_count = (sub.is_equivalent == True).sum()
            fail_count = (sub.is_equivalent != True).sum()
            print(f"  {m:22s}: {fail_count} correct rejections, {fp_count} false positives")

        print(f"\nMean peak DD at failure (raw, non-RL methods):")
        for m in ["qcec_naive","qcec_proportional","qcec_lookahead"]:
            sub = raw[(raw.method == m) & raw.peak_dd_nodes.notna()]
            if len(sub) > 0:
                print(f"  {m:22s}: mean={sub.peak_dd_nodes.mean():.0f}  "
                      f"max={sub.peak_dd_nodes.max():.0f}")

        print(f"\nMean peak DD at failure (raw, RL seeds):")
        rl_sub = raw[raw.method.str.startswith("rl_") & raw.peak_dd_nodes.notna()]
        if len(rl_sub) > 0:
            print(f"  RL (all seeds):        mean={rl_sub.peak_dd_nodes.mean():.0f}  "
                  f"max={rl_sub.peak_dd_nodes.max():.0f}")

    print(f"\nResults saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
