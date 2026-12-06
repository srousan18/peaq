"""Run selected QCEC baselines on one circuit pair and plot DD size.

Examples:
    .venv/bin/python inference_baselines.py
    .venv/bin/python inference_baselines.py wstate_15q
    .venv/bin/python inference_baselines.py dj_10q --output dj_baselines.png
    .venv/bin/python inference_baselines.py dj_10q --methods qcec_lookahead
    .venv/bin/python inference_baselines.py dj_10q --methods qcec_naive qcec_proportional

The circuit name selects matching files in circuits/alg and circuits/compiled.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from qiskit import QuantumCircuit

from benchmark_qcec_python_updated import MAX_STEPS, run_single
from identity_keeper_env_updated import IdentityKeeperEnv


REPO = Path(__file__).resolve().parent
CIRCUIT_NAME = "dj_10q"
OUTPUT_PLOT = "baseline_dd_nodes.png"
METHOD_LABELS = {
    "qcec_naive": "Naive",
    "qcec_proportional": "Proportional",
    "qcec_lookahead": "Lookahead",
}


def plot_dd_node_counts(results, histories, circuit_name, output_path=OUTPUT_PLOT):
    """Save one panel per selected method, including initial and final DD sizes."""
    methods = list(results)
    fig = Figure(figsize=(5 * len(methods), 5), layout="constrained")
    axes = fig.subplots(1, len(methods), sharex=True, sharey=True, squeeze=False)[0]
    for ax, scheme in zip(axes, methods):
        counts = histories[scheme]
        peak_nodes = max(counts)
        peak_step = counts.index(peak_nodes)
        metrics = results[scheme]

        ax.step(range(len(counts)), counts, where="post", label="DD nodes")
        ax.axhline(peak_nodes, color="tab:red", linestyle="--", alpha=0.7,
                   label=f"Peak: {peak_nodes:,} nodes")
        ax.scatter([peak_step], [peak_nodes], color="tab:red", zorder=3)
        ax.set_title(
            f"{METHOD_LABELS[scheme]}\n"
            f"{metrics['result'].upper()} | {metrics['total_steps']} steps"
        )
        ax.set_xlabel("Verification step (0 = initial state)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[0].set_ylabel("DD node count")
    fig.suptitle(f"Intermediate DD Node Count During Verification — {circuit_name}")
    fig.savefig(output_path, dpi=200)
    print(f"\nDD node-count plot saved to: {output_path}")


def test_baselines(circuit_name=CIRCUIT_NAME, output_path=OUTPUT_PLOT, methods=None):
    # Preserve selection order and run repeated method names only once.
    methods = list(dict.fromkeys(METHOD_LABELS if methods is None else methods))
    if not methods:
        raise ValueError("Select at least one baseline method.")
    unknown = [method for method in methods if method not in METHOD_LABELS]
    if unknown:
        raise ValueError(f"Unknown baseline methods: {', '.join(unknown)}")

    alg_path = REPO / "circuits" / "alg" / f"{circuit_name}.qasm"
    comp_path = REPO / "circuits" / "compiled" / f"{circuit_name}.qasm"
    for circuit_path in (alg_path, comp_path):
        if not circuit_path.is_file():
            raise FileNotFoundError(f"Circuit file not found: {circuit_path}")

    print("--- Loading Test Circuits ---")
    circuit_1 = QuantumCircuit.from_qasm_file(str(alg_path))
    circuit_2 = QuantumCircuit.from_qasm_file(str(comp_path))
    print(f"Test Circuit:       {circuit_name}")
    print(f"Original Circuit:   {alg_path}")
    print(f"Compiled Circuit:   {comp_path}")
    print(f"Test Circuit Depth: {circuit_1.depth() + circuit_2.depth()}")
    print(f"Test Circuit Size:  {circuit_1.size() + circuit_2.size()}")

    results = {}
    histories = {}
    for scheme in methods:
        print(f"\n--- Running {METHOD_LABELS[scheme]} ---", flush=True)
        # Match the baseline benchmark settings, with a fresh DD for each method.
        env = IdentityKeeperEnv(
            str(alg_path),
            str(comp_path),
            sequence_window=4,
            max_steps=MAX_STEPS,
            dd_limit=60000,
            reorder_mqt=False,
            auto_cancel_identity_matches=False,
        )
        histories[scheme] = []
        try:
            metrics = run_single(scheme, env, node_counts=histories[scheme])
        finally:
            env.close()
        results[scheme] = metrics

        print(f"Result Status:    {metrics['result'].upper()}")
        print(f"Equivalence:      {metrics['is_equivalent']}")
        print(f"Total Steps:      {metrics['total_steps']}")
        print(f"Peak DD Nodes:    {metrics['peak_dd_nodes']}")
        print(f"Final DD Nodes:   {histories[scheme][-1]}")
        print(f"Env/C++ Logic:    {metrics['env_step_time']:.4f}s")
        print(f"Total Wall Time:  {metrics['total_wall_time']:.4f}s")

    plot_dd_node_counts(results, histories, circuit_name, output_path)
    return results, histories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "circuit_name", nargs="?", default=CIRCUIT_NAME,
        help="Circuit filename stem shared by circuits/alg and circuits/compiled",
    )
    parser.add_argument("--output", default=OUTPUT_PLOT, help="Output plot path")
    parser.add_argument(
        "--methods", nargs="+", choices=list(METHOD_LABELS),
        help="Baseline methods to run, in plot order (default: all methods)",
    )
    args = parser.parse_args()
    try:
        test_baselines(args.circuit_name, args.output, methods=args.methods)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
