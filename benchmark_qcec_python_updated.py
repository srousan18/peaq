
"""
Benchmark QCEC-like checkers using the MQT-linear environment.
Outputs results to benchmark_qcec_python_linear.csv
"""

from __future__ import annotations

import os
import time

import pandas as pd
from identity_keeper_env_updated import IdentityKeeperEnv

SCHEMES = ["qcec_naive", "qcec_proportional", "qcec_lookahead"]
BENCHMARKS = {
    "dj": range(2, 21),
    "ghz": range(2, 21),
    "qnn": range(2, 21),
    "wstate": range(2, 21),
    "qaoa": range(2, 20),
    "bv": range(2, 21),
    "graphstate": range(3, 21),
    "qftentangled": range(2, 17),
    "vqe_su2": range(2, 21),
    "vqe_real_amp": range(2, 21),
}
MAX_STEPS = 50000
OUTPUT_CSV = "benchmark_qcec_python_linear.csv"


def select_baseline_action(scheme_name, env, steps, valid_sides=None):
    """Choose the next side using the benchmark's fixed linear gate streams."""
    if scheme_name not in SCHEMES:
        raise ValueError(f"Unknown baseline method: {scheme_name}")
    valid_left, valid_right = env.action_masks() if valid_sides is None else valid_sides
    if not valid_left and not valid_right:
        return None
    if not valid_right:
        return 0
    if not valid_left:
        return 1
    if scheme_name == "qcec_naive":
        return 0 if steps % 2 == 0 else 1
    if scheme_name == "qcec_proportional":
        left, right = env.initial_left_count, env.initial_right_count
        mini, maxi = min(left, right), max(left, right)
        ratio = max((maxi + mini // 2) // mini, 1) if mini else 1
        majority_turn = steps % (ratio + 1) < ratio
        return int(not majority_turn) if left >= right else int(majority_turn)

    left_op = env.board_left.current()
    right_op = env.board_right.current()
    size_left = env.keeper.peek_left_size(left_op) if left_op is not None else float("inf")
    size_right = env.keeper.peek_right_size(right_op) if right_op is not None else float("inf")
    return 0 if size_left <= size_right else 1


def run_single(
    scheme_name: str,
    env: IdentityKeeperEnv,
    *,
    node_counts: list[int] | None = None,
):
    """Run a baseline, optionally recording DD size at reset and each step."""
    obs, _ = env.reset()
    if node_counts is not None:
        node_counts.clear()
        node_counts.append(env.keeper.node_count)
    done = False
    steps = 0
    env_step_time = 0.0
    info = {}

    start_total = time.time()

    # Handle episodes that are already resolved after reset, e.g.
    # auto-cancel removes all remaining operations before the first action.
    valid_left, valid_right = env.action_masks()
    if not valid_left and not valid_right:
        is_equiv, _ = env.keeper.check_equivalence()
        total_wall_time = time.time() - start_total
        return {
            "rl_inference_time": 0.0,
            "env_step_time": 0.0,
            "total_wall_time": round(total_wall_time, 6),
            "total_steps": 0,
            "total_reward": 0.0,
            "peak_dd_nodes": getattr(env, "max_nodes_peak", env.keeper.node_count),
            "result": "solved" if is_equiv else "failed",
            "is_equivalent": is_equiv,
        }

    while not done:
        valid_left, valid_right = env.action_masks()

        # Auto-cancellation during reset() can finish trivial instances before
        # the benchmark takes its first action. Force one env.step call so we
        # get a proper terminal info dict instead of result=unknown.
        if not valid_left and not valid_right:
            t1 = time.time()
            obs, reward, terminated, truncated, info = env.step(0)
            env_step_time += time.time() - t1
            steps += 1
            if node_counts is not None:
                node_counts.append(env.keeper.node_count)
            done = terminated or truncated
            break

        action = select_baseline_action(scheme_name, env, steps, (valid_left, valid_right))

        t1 = time.time()
        obs, reward, terminated, truncated, info = env.step(action)
        env_step_time += time.time() - t1
        if node_counts is not None:
            node_counts.append(env.keeper.node_count)

        done = terminated or truncated
        steps += 1

    total_wall_time = time.time() - start_total

    return {
        "rl_inference_time": 0.0,
        "env_step_time": round(env_step_time, 6),
        "total_wall_time": round(total_wall_time, 6),
        "total_steps": steps,
        "total_reward": 0.0,
        "peak_dd_nodes": info.get("max_nodes_peak", 0),
        "result": info.get("result", "unknown"),
        "is_equivalent": info.get("is_equivalent", None),
    }


def main():
    rows = []
    total_combos = len(SCHEMES) * sum(len(qr) for qr in BENCHMARKS.values())
    done_count = 0

    for scheme_name in SCHEMES:
        print(f"\n{'=' * 60}")
        print(f"Running Scheme: {scheme_name}")
        print(f"{'=' * 60}")

        for bench, qubit_range in BENCHMARKS.items():
            for n_qubits in qubit_range:
                done_count += 1
                alg_path = f"circuits/alg/{bench}_{n_qubits}q.qasm"
                comp_path = f"circuits/compiled/{bench}_{n_qubits}q.qasm"

                if not os.path.exists(alg_path) or not os.path.exists(comp_path):
                    print(f"  [{done_count}/{total_combos}] SKIP {bench}_{n_qubits}q (file missing)")
                    continue

                print(
                    f"  [{done_count}/{total_combos}] {scheme_name} | {bench} | {n_qubits}q ...",
                    end=" ",
                    flush=True,
                )

                try:
                    env = IdentityKeeperEnv(
                        alg_path,
                        comp_path,
                        sequence_window=4,
                        max_steps=MAX_STEPS,
                        dd_limit=60000,
                        reorder_mqt=False,
                        auto_cancel_identity_matches=False,
                    )

                    metrics = run_single(scheme_name, env)
                    env.close()

                    row = {
                        "model": scheme_name,
                        "benchmark": bench,
                        "n_qubits": n_qubits,
                        **metrics,
                    }
                    rows.append(row)

                    status = "✓" if metrics["result"] == "solved" else f"✗ ({metrics['result']})"
                    print(
                        f"{status}  t={metrics['total_wall_time']:.3f}s  "
                        f"steps={metrics['total_steps']}  peak_dd={metrics['peak_dd_nodes']}"
                    )

                except Exception as exc:
                    print(f"ERROR: {exc}")
                    rows.append({
                        "model": scheme_name,
                        "benchmark": bench,
                        "n_qubits": n_qubits,
                        "rl_inference_time": None,
                        "env_step_time": None,
                        "total_wall_time": None,
                        "total_steps": None,
                        "total_reward": None,
                        "peak_dd_nodes": None,
                        "result": f"error: {exc}",
                        "is_equivalent": None,
                    })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n{'=' * 60}")
    print(f"Results saved to {OUTPUT_CSV}  ({len(df)} rows)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
