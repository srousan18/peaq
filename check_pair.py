"""
check_pair.py
=============
Check two circuits for equivalence with a trained Peaq policy.

  python check_pair.py circuits/alg/qaoa_10q.qasm circuits/compiled/qaoa_10q.qasm
  python check_pair.py A.qasm B.qasm --cluster          # Cluster preprocessing first
  python check_pair.py A.qasm B.qasm --model ppo_identity_keeper_v4_general_s2024

Uses the settings of the paper's evaluation: W = 20 frontier slots and K = 4 peeks per
circuit, a limit of 2e4 DD nodes, and the identity test with MQT QCEC's 1e-8 threshold
for rounding errors.
"""
import argparse
import time

from qiskit import QuantumCircuit
from sb3_contrib import MaskablePPO

from functional_cluster_profiler import preprocess_functional_clusters
from identity_keeper_env import IdentityKeeperEnv


def check(qc1, qc2, model, cluster=False, node_limit=20000):
    """Returns (verdict, peak DD nodes, steps, seconds). Verdict: 'equivalent',
    'not equivalent', or 'inconclusive' (node or step limit reached)."""
    t0 = time.perf_counter()
    if cluster:
        r = preprocess_functional_clusters(qc1, qc2, sound=True)
        if r["fully_verified"]:  # Cluster removed every gate: equivalent, no DD built
            return "equivalent", 0, 0, time.perf_counter() - t0
        qc1, qc2 = r["reduced_qc1"], r["reduced_qc2"]

    env = IdentityKeeperEnv(qc1, qc2, max_action_slots=20, max_peek_gates=4, dd_limit=node_limit,
                            max_steps=max(3000, qc1.size() + qc2.size() + 10),
                            identity_tolerance=1e-8)
    obs, _ = env.reset()
    done, steps, info = False, 0, {}
    while not done:
        action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1

    verdict = {"solved": "equivalent", "failed": "not equivalent"}.get(info.get("result"), "inconclusive")
    return verdict, int(info.get("max_nodes_peak", env.max_nodes_peak)), steps, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("circuit1", help="QASM file of the first circuit")
    ap.add_argument("circuit2", help="QASM file of the second circuit")
    ap.add_argument("--model", default="ppo_identity_keeper_v4_general_1525",
                    help="trained policy (.zip, extension optional)")
    ap.add_argument("--cluster", action="store_true", help="apply Cluster preprocessing first")
    args = ap.parse_args()

    qc1 = QuantumCircuit.from_qasm_file(args.circuit1)
    qc2 = QuantumCircuit.from_qasm_file(args.circuit2)
    model = MaskablePPO.load(args.model, device="cpu")
    print(f"{qc1.num_qubits} qubits, {qc1.size()} + {qc2.size()} gates")

    verdict, peak, steps, seconds = check(qc1, qc2, model, cluster=args.cluster)
    print(f"verdict:       {verdict}")
    print(f"peak DD nodes: {peak}")
    print(f"steps:         {steps}")
    print(f"time:          {seconds:.3f} s")


if __name__ == "__main__":
    main()
