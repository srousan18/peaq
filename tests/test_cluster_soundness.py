"""Soundness tests for the Cluster preprocessor (functional_cluster_profiler.py).

A preprocessing step is sound iff the residual pair is equivalent exactly when the
original pair is (up to global phase). Ground truth here is exact unitaries.

    .venv/bin/python -m unittest tests/test_cluster_soundness.py -v
    CLUSTER_TEST_TRIALS=4000 .venv/bin/python -m unittest tests/test_cluster_soundness.py
"""
import os
import sys
import unittest

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from functional_cluster_profiler import preprocess_functional_clusters  # noqa: E402

TRIALS = int(os.getenv("CLUSTER_TEST_TRIALS", "1500"))


def equivalent(a: QuantumCircuit, b: QuantumCircuit) -> bool:
    if a.size() == 0 and b.size() == 0:
        return True
    return Operator(a).equiv(Operator(b))


def residual_verdict(g, gp, sound):
    r = preprocess_functional_clusters(g, gp, sound=sound)
    return equivalent(r["reduced_qc1"], r["reduced_qc2"]), r


def pair(build_g, build_gp, n=2):
    g, gp = QuantumCircuit(n), QuantumCircuit(n)
    build_g(g)
    build_gp(gp)
    return g, gp


# Non-equivalent pairs that the submitted Cluster reduces to equivalent residuals.
REPRODUCERS = {
    # mismatched outer anchors, matching middle CZ; originals are distinct diagonals
    "cz_sandwich": pair(lambda c: (c.cx(0, 1), c.cz(0, 1), c.cx(0, 1)),
                                  lambda c: (c.cx(1, 0), c.cz(0, 1), c.cx(1, 0))),
    # native gates, anchor pass: CX01 vs SWAP
    "native_anchor_after_failure": pair(lambda c: (c.cx(0, 1), c.cx(0, 1), c.cx(0, 1)),
                                        lambda c: (c.cx(1, 0), c.cx(0, 1), c.cx(1, 0))),
    # native gates, segment pass: RZZ(0.7) vs RZ(0.7) on q1
    "native_middle_segment": pair(lambda c: (c.cx(0, 1), c.rz(0.7, 1), c.cx(0, 1)),
                                  lambda c: (c.cx(1, 0), c.rz(0.7, 1), c.cx(1, 0))),
}


def rand_gate(qc, rng):
    n = qc.num_qubits
    r = rng.random()
    if r < 0.35 and n >= 2:
        a, b = rng.choice(n, 2, replace=False)
        qc.cx(int(a), int(b))
    elif r < 0.65:
        qc.rz(float(rng.uniform(0, 2 * np.pi)), int(rng.integers(n)))
    elif r < 0.9:
        qc.sx(int(rng.integers(n)))
    else:
        qc.x(int(rng.integers(n)))


def h_native(qc, q):  # H up to global phase in {rz, sx}
    qc.rz(np.pi / 2, q)
    qc.sx(q)
    qc.rz(np.pi / 2, q)


def rewritten(g, rng, mutate):
    """Equivalence-preserving local rewrites of g, plus optionally one breaking mutation."""
    out = QuantumCircuit(g.num_qubits)
    mut_at = int(rng.integers(len(g.data))) if mutate else -1
    for k, inst in enumerate(g.data):
        qs = [g.find_bit(q).index for q in inst.qubits]
        name = inst.operation.name
        if k == mut_at:
            m = rng.integers(4)
            if m == 0:
                continue
            if m == 1 and name == "cx":
                out.cx(qs[1], qs[0])
            elif m == 2 and name == "rz":
                out.rz(float(inst.operation.params[0]) + 0.3, qs[0])
            else:
                rand_gate(out, rng)
            continue
        p = rng.random()
        if name == "cx" and p < 0.3:
            for q in qs:
                h_native(out, q)
            out.cx(qs[1], qs[0])
            for q in qs:
                h_native(out, q)
        elif name == "rz" and p < 0.3:
            th, a = float(inst.operation.params[0]), float(rng.uniform(0, 1))
            out.rz(a, qs[0])
            out.rz(th - a, qs[0])
        else:
            out.append(inst.operation, qs)
        if rng.random() < 0.1:
            q = int(rng.integers(g.num_qubits))
            out.x(q)
            out.x(q)
    return out


def sandwich(rng, n):
    """P^-1 C P vs P'^-1 C P': the CZ-sandwich pattern with random blocks."""
    def block():
        b = QuantumCircuit(n)
        for _ in range(int(rng.integers(1, 4))):
            rand_gate(b, rng)
        return b
    p, pp, c = block(), block(), block()
    g, gp = QuantumCircuit(n), QuantumCircuit(n)
    for circ, side in ((g, p), (gp, pp)):
        circ.compose(side, inplace=True)
        circ.compose(c, inplace=True)
        circ.compose(side.inverse(), inplace=True)
    return g, gp


def random_pairs(trials, seed):
    rng = np.random.default_rng(seed)
    for t in range(trials):
        n = int(rng.integers(2, 5))
        if t % 2 == 0:
            g = QuantumCircuit(n)
            for _ in range(int(rng.integers(4, 15))):
                rand_gate(g, rng)
            yield g, rewritten(g, rng, mutate=rng.random() < 0.5)
        else:
            yield sandwich(rng, n)


class ReproducerTests(unittest.TestCase):
    def test_submitted_mode_has_known_false_equivalences(self):
        for name, (g, gp) in REPRODUCERS.items():
            with self.subTest(name):
                self.assertFalse(equivalent(g, gp))
                eq, r = residual_verdict(g, gp, sound=False)
                self.assertTrue(eq, "expected the documented false equivalence")
                self.assertFalse(r["fully_verified"])

    def test_sound_mode_preserves_verdict(self):
        for name, (g, gp) in REPRODUCERS.items():
            with self.subTest(name):
                eq, r = residual_verdict(g, gp, sound=True)
                self.assertFalse(eq)
                self.assertFalse(r["fully_verified"])


class RandomDifferentialTests(unittest.TestCase):
    def test_sound_mode_never_changes_verdict(self):
        bad = []
        for k, (g, gp) in enumerate(random_pairs(TRIALS, seed=2027)):
            truth = equivalent(g, gp)
            eq, r = residual_verdict(g, gp, sound=True)
            if eq != truth or (r["fully_verified"] and not truth):
                bad.append((k, truth, eq, r["fully_verified"]))
        self.assertEqual(bad, [], f"{len(bad)}/{TRIALS} verdict changes")


class BenchmarkCoverageTests(unittest.TestCase):
    """Sound mode must keep every analytical certificate of the submitted mode."""

    PAIRS = [("dj", 5), ("ghz", 6), ("qnn", 4), ("wstate", 5), ("vqe_su2", 5),
             ("vqe_real_amp", 5), ("bv", 4), ("bv", 9), ("graphstate", 4),
             ("graphstate", 7), ("qftentangled", 2), ("qftentangled", 5), ("qaoa", 2), ("qaoa", 6)]

    def test_certificates_unchanged(self):
        for fam, n in self.PAIRS:
            alg = os.path.join(REPO, "circuits", "alg", f"{fam}_{n}q.qasm")
            comp = os.path.join(REPO, "circuits", "compiled", f"{fam}_{n}q.qasm")
            if not (os.path.exists(alg) and os.path.exists(comp)):
                continue
            with self.subTest(f"{fam}_{n}q"):
                g, gp = QuantumCircuit.from_qasm_file(alg), QuantumCircuit.from_qasm_file(comp)
                old = preprocess_functional_clusters(g, gp, sound=False)
                new = preprocess_functional_clusters(g, gp, sound=True)
                self.assertEqual(old["fully_verified"], new["fully_verified"])
                eq = equivalent(new["reduced_qc1"], new["reduced_qc2"])
                self.assertEqual(eq, equivalent(g, gp))


if __name__ == "__main__":
    unittest.main()
