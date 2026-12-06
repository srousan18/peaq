"""
experiments/compile_tket.py
===========================
Second compiler for the rebuttal: compile the MQT Bench algorithm-level circuits with
Quantinuum TKET to the paper's gate set {Rz, SX, X, CX} and write QASM files that
rebuttal_eval.py (suite "tket") pairs with the original circuits.

  tket_full   FullPeepholeOptimise(allow_swaps=False), then rebase
  tket_synth  SynthesiseTket, then rebase

Swaps are never turned into implicit qubit permutations, so each output implements the
input unitary on the same qubit labels. Runs in its own environment with pytket only
(no qiskit), e.g.
  uv venv venv_tket --python 3.12 && uv pip install --python venv_tket/bin/python pytket
  venv_tket/bin/python experiments/compile_tket.py --out results/rebuttal/pairs/tket
"""

import argparse
import os

from pytket.circuit import OpType
from pytket.passes import (AutoRebase, DecomposeBoxes, FullPeepholeOptimise, RemoveRedundancies,
                           SynthesiseTket)
from pytket.qasm import circuit_from_qasm, circuit_to_qasm_str

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILIES = ["dj", "ghz", "qnn", "wstate", "qaoa", "bv", "graphstate", "qftentangled", "vqe_su2", "vqe_real_amp"]
SIZES = [4, 8, 12, 16, 20]
GATES = {OpType.CX, OpType.Rz, OpType.SX, OpType.X}
STRATEGIES = {
    "tket_full": lambda: FullPeepholeOptimise(allow_swaps=False),
    "tket_synth": lambda: SynthesiseTket(),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    for name, make_pass in STRATEGIES.items():
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        for fam in FAMILIES:
            for n in [s for s in SIZES if s <= (16 if fam == "qftentangled" else 20)]:
                src = os.path.join(_REPO, "circuits", "alg", f"{fam}_{n}q.qasm")
                if not os.path.exists(src):
                    continue
                try:
                    circ = circuit_from_qasm(src)
                    DecomposeBoxes().apply(circ)  # gates the QASM file defines itself
                    make_pass().apply(circ)
                    AutoRebase(GATES).apply(circ)
                    RemoveRedundancies().apply(circ)
                    AutoRebase(GATES).apply(circ)
                    if circ.implicit_qubit_permutation() != {q: q for q in circ.qubits}:
                        circ.replace_implicit_wire_swaps()
                        AutoRebase(GATES).apply(circ)
                    qasm = circuit_to_qasm_str(circ, header="qelib1")
                except Exception as e:  # report and keep going
                    print(f"{name} {fam}_{n}q: FAILED {type(e).__name__}: {e}")
                    continue
                with open(os.path.join(args.out, name, f"{fam}_{n}q.qasm"), "w") as f:
                    f.write(qasm)
                print(f"{name} {fam}_{n}q: {circ.n_gates} gates, {circ.n_gates_of_type(OpType.CX)} CX")


if __name__ == "__main__":
    main()
