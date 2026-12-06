"""
experiments/check_permuted_pairs.py
===================================
Why are 29 MQT Bench pairs (GraphState >= 6q, QFT-Entangled >= 3q) non-equivalent?

For every such pair small enough for dense unitaries, test whether the compiled circuit is
the algorithm circuit up to qubit permutations, i.e. whether M = U_comp U_alg^dag maps every
basis state to a single basis state (a monomial matrix), and which bit permutation it is.
  output_permutation:   U_comp ~ P U_alg          (final SWAPs elided by the compiler)
  qubit_relabeling:     U_comp ~ P U_alg P^dag    (circuit compiled on relabelled qubits)

  .venv/bin/python experiments/check_permuted_pairs.py --out results/rebuttal/permuted_pairs.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NON_EQUIVALENT = [("graphstate", n) for n in range(6, 21)] + [("qftentangled", n) for n in range(3, 17)]


def bit_permutation_matrix(sigma, n):
    """P|x> = |y> with bit sigma[i] of y equal to bit i of x (little-endian, as Qiskit)."""
    dim = 2 ** n
    P = np.zeros((dim, dim))
    for x in range(dim):
        y = 0
        for i in range(n):
            if (x >> i) & 1:
                y |= 1 << sigma[i]
        P[y, x] = 1
    return P


def up_to_phase(a, b):
    idx = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    if abs(b[idx]) < 1e-9:
        return False
    return np.allclose(a, (a[idx] / b[idx]) * b, atol=1e-6)


def analyse(family, n):
    ua = Operator(QuantumCircuit.from_qasm_file(os.path.join(_REPO, "circuits", "alg", f"{family}_{n}q.qasm"))).data
    uc = Operator(QuantumCircuit.from_qasm_file(os.path.join(_REPO, "circuits", "compiled", f"{family}_{n}q.qasm"))).data
    m = uc @ ua.conj().T
    absm = np.abs(m)
    monomial = bool(np.allclose(absm.max(axis=0), 1, atol=1e-6) and np.allclose(absm.sum(axis=0), 1, atol=1e-6))
    row = {"pair_id": f"{family}_{n}q", "family": family, "num_qubits": n,
           "equivalent": up_to_phase(uc, ua), "monomial": monomial}
    if monomial:
        image = absm.argmax(axis=0)                     # column x -> row pi(x)
        sigma = [int(np.log2(image[1 << i])) if image[1 << i] and (image[1 << i] & (image[1 << i] - 1)) == 0
                 else None for i in range(n)]
        row["bit_permutation"] = None if None in sigma else sigma
        if None not in sigma:
            P = bit_permutation_matrix(sigma, n)
            row["output_permutation"] = up_to_phase(uc, P @ ua)
            row["qubit_relabeling"] = up_to_phase(uc, P @ ua @ P.T)
        if sigma == list(range(n)):
            row.update(diagonal_difference(np.diag(m) / m[0, 0], n))
    return row


def diagonal_difference(d, n):
    """Is the diagonal difference D a product of Z and CZ gates? If so, which ones.
    (A graph state H^n then CZ on edges E differs from one with edges E' by CZ on E xor E'.)"""
    if not (np.allclose(np.abs(d), 1, atol=1e-6) and np.allclose(d.imag, 0, atol=1e-6)):
        return {"diagonal_is_z_cz": False}
    s = np.sign(d.real)
    z = [i for i in range(n) if s[1 << i] < 0]
    cz = [(i, j) for i in range(n) for j in range(i + 1, n)
          if s[(1 << i) | (1 << j)] * s[1 << i] * s[1 << j] < 0]
    x = np.arange(2 ** n)
    bits = (x[:, None] >> np.arange(n)) & 1
    parity = bits[:, z].sum(1) + sum(bits[:, i] * bits[:, j] for i, j in cz)
    match = bool(np.array_equal(s, np.where(np.asarray(parity) % 2, -1.0, 1.0)))
    return {"diagonal_is_z_cz": match, "z_gates": z if match else None, "cz_gates": cz if match else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-qubits", type=int, default=11)
    args = ap.parse_args()
    rows = []
    for family, n in NON_EQUIVALENT:
        if n > args.max_qubits:
            continue
        r = analyse(family, n)
        rows.append(r)
        print(r, flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
