import gc
import os
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.random import random_circuit


class DynamicCircuitGenerator:
    """
    Dynamic equivalent-circuit generator with optional specialist curricula.

    difficulty=3 is intentionally the default: algorithmic circuit vs optimized
    hardware-basis circuit. This is the realistic setting you wanted, not a bug.

    specialty options:
      - general: balanced mixture close to your previous Lego-block curriculum
      - entangled: more GraphState/QAOA/QFT-like dense entanglement
      - parametric: more VQE/QAOA/QNN-like parameterized templates
      - template: repeated layered circuits where topology repeats but parameters change
    """

    def __init__(
        self,
        min_qubits=2,
        max_qubits=5,
        min_depth=5,
        max_depth=30,
        difficulty=3,
        specialty=None,
        pool_size=400,
    ):
        self.min_qubits = min_qubits
        self.max_qubits = max_qubits
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.difficulty = difficulty
        self.specialty = (specialty or os.getenv("TRAIN_SPECIALTY", "general")).lower()
        self.pool_size = pool_size

        self.gate_set = ["rz", "sx", "x", "cx"]
        self.alg_gate_set = [
            "h", "x", "y", "z", "s", "sdg", "t", "tdg",
            "rx", "ry", "rz", "cx", "cz", "swap", "ccx", "rzz",
        ]

        self.circuit_pool = []
        self._generate_pool()

    def _rand_size(self):
        n_qubits = np.random.randint(self.min_qubits, self.max_qubits + 1)
        current_max_depth = min(self.max_depth, n_qubits * 5)
        safe_min_depth = min(self.min_depth, current_max_depth)
        depth = np.random.randint(safe_min_depth, current_max_depth + 1)
        return n_qubits, depth

    def _sample_family(self):
        distributions = {
            "general": [
                ("qaoa", 0.20),
                ("qnn", 0.20),
                ("graph", 0.15),
                ("bv", 0.10),
                ("qft", 0.05),
                ("random", 0.30),
            ],
            "entangled": [
                ("graph", 0.35),
                ("qaoa", 0.25),
                ("qft", 0.20),
                ("random", 0.20),
            ],
            "parametric": [
                ("qaoa", 0.30),
                ("qnn", 0.25),
                ("template", 0.25),
                ("random_param", 0.20),
            ],
            "template": [
                ("template", 0.40),
                ("qnn", 0.20),
                ("qaoa", 0.20),
                ("bv", 0.20),
            ],
        }
        dist = distributions.get(self.specialty, distributions["general"])
        r = np.random.random()
        acc = 0.0
        for name, prob in dist:
            acc += prob
            if r <= acc:
                return name
        return dist[-1][0]

    def _make_qaoa(self, n_qubits, depth):
        qc = QuantumCircuit(n_qubits)
        p_layers = np.random.randint(1, max(2, depth // 3))
        for _ in range(p_layers):
            for q in range(n_qubits):
                qc.rz(np.random.uniform(0, 2 * np.pi), q)
            for q in range(n_qubits - 1):
                qc.rzz(np.random.uniform(0, 2 * np.pi), q, q + 1)
            for q in range(n_qubits):
                qc.rx(np.random.uniform(0, 2 * np.pi), q)
        return qc

    def _make_qnn(self, n_qubits, depth):
        qc = QuantumCircuit(n_qubits)
        num_layers = np.random.randint(2, max(3, depth // 2))
        for _ in range(num_layers):
            for q in range(n_qubits):
                qc.ry(np.random.uniform(0, 2 * np.pi), q)
            for q in range(n_qubits - 1):
                qc.cx(q, q + 1)
            if np.random.random() < 0.5:
                for q in range(n_qubits):
                    qc.rz(np.random.uniform(0, 2 * np.pi), q)
        return qc

    def _make_graph(self, n_qubits, depth):
        qc = QuantumCircuit(n_qubits)
        for q in range(n_qubits):
            qc.h(q)
        num_layers = np.random.randint(1, max(2, depth // 3))
        for _ in range(num_layers):
            for q in range(n_qubits - 1):
                if np.random.random() < 0.7:
                    qc.cz(q, q + 1) if np.random.random() < 0.5 else qc.cx(q, q + 1)
            if n_qubits > 3:
                for _ in range(n_qubits // 2):
                    q1, q2 = np.random.choice(range(n_qubits), size=2, replace=False)
                    qc.cz(q1, q2) if np.random.random() < 0.5 else qc.cx(q1, q2)
        for q in range(n_qubits):
            if np.random.random() < 0.3:
                qc.rz(np.random.uniform(0, 2 * np.pi), q)
        return qc

    def _make_bv(self, n_qubits, depth):
        qc = QuantumCircuit(n_qubits)
        ancilla = np.random.randint(0, n_qubits)
        qc.h(ancilla)
        qc.z(ancilla)
        for q in range(n_qubits):
            if q != ancilla:
                qc.h(q)
        for q in range(n_qubits):
            if q != ancilla and np.random.random() < 0.5:
                qc.cx(q, ancilla)
        for q in range(n_qubits):
            if q != ancilla:
                qc.h(q)
        return qc

    def _make_qft_like(self, n_qubits, depth):
        qc = QuantumCircuit(n_qubits)
        for q in range(n_qubits):
            qc.h(q)
            for target in range(q + 1, n_qubits):
                if np.random.random() < 0.5:
                    angle = np.random.uniform(0, np.pi / 2)
                    qc.cx(target, q)
                    qc.rz(angle, q)
                    qc.cx(target, q)
        return qc

    def _make_template(self, n_qubits, depth):
        """Repeated block curriculum: same topology, fresh parameters per layer."""
        qc = QuantumCircuit(n_qubits)
        layers = np.random.randint(2, max(3, depth // 2))
        entangler = "linear" if np.random.random() < 0.7 else "ring"
        for _ in range(layers):
            for q in range(n_qubits):
                qc.ry(np.random.uniform(0, 2 * np.pi), q)
                qc.rz(np.random.uniform(0, 2 * np.pi), q)
            for q in range(n_qubits - 1):
                qc.cx(q, q + 1)
            if entangler == "ring" and n_qubits > 2:
                qc.cx(n_qubits - 1, 0)
        return qc

    def _make_random(self, n_qubits, depth, force_param=False, seed=42):
        qc = random_circuit(n_qubits, depth, measure=False)
        qc = transpile(qc, basis_gates=self.alg_gate_set, optimization_level=0, seed_transpiler=seed)
        if force_param or np.random.random() < 0.4:
            num_extra = np.random.randint(n_qubits, n_qubits * 2 + 1)
            for _ in range(num_extra):
                q = np.random.randint(0, n_qubits)
                angle = np.random.uniform(0, 2 * np.pi)
                qc.rz(angle, q) if np.random.random() < 0.5 else qc.ry(angle, q)
        return qc

    def _make_algorithmic_circuit(self, i):
        n_qubits, depth = self._rand_size()
        family = self._sample_family()
        if family == "qaoa":
            return self._make_qaoa(n_qubits, depth)
        if family == "qnn":
            return self._make_qnn(n_qubits, depth)
        if family == "graph":
            return self._make_graph(n_qubits, depth)
        if family == "bv":
            return self._make_bv(n_qubits, depth)
        if family == "qft":
            return self._make_qft_like(n_qubits, depth)
        if family == "template":
            return self._make_template(n_qubits, depth)
        if family == "random_param":
            return self._make_random(n_qubits, depth, force_param=True, seed=42 + i)
        return self._make_random(n_qubits, depth, force_param=False, seed=42 + i)

    def _pair_from_algorithmic(self, qc_alg, i):
        if self.difficulty == 0:
            qc_base = transpile(qc_alg, basis_gates=self.gate_set, optimization_level=1, seed_transpiler=42 + i)
            return qc_base, qc_base.copy()
        if self.difficulty == 1:
            qc_base = transpile(qc_alg, basis_gates=self.gate_set, optimization_level=1, seed_transpiler=42 + i)
            qc_comp = transpile(qc_alg, basis_gates=self.gate_set, optimization_level=1, seed_transpiler=43 + i)
            return qc_base, qc_comp
        if self.difficulty == 2:
            qc_base = transpile(qc_alg, basis_gates=self.gate_set, optimization_level=1, seed_transpiler=42 + i)
            qc_comp = transpile(qc_alg, basis_gates=self.gate_set, optimization_level=3, seed_transpiler=44 + i)
            return qc_base, qc_comp

        # difficulty=3: algorithmic vs optimized hardware-basis compiled implementation.
        qc_comp = transpile(qc_alg, basis_gates=self.gate_set, optimization_level=3, seed_transpiler=45 + i)
        return qc_alg, qc_comp

    def _generate_pool(self):
        print(
            f"[Generator] Building {self.pool_size} circuits | specialty={self.specialty} | difficulty={self.difficulty}",
            flush=True,
        )
        self.circuit_pool = []
        for i in range(self.pool_size):
            qc_alg = self._make_algorithmic_circuit(i)
            self.circuit_pool.append(self._pair_from_algorithmic(qc_alg, i))
        gc.collect()
        print("[Generator] Pool built successfully!", flush=True)

    def generate(self):
        idx = np.random.randint(0, len(self.circuit_pool))
        qc_left, qc_right = self.circuit_pool[idx]
        return qc_left.copy(), qc_right.copy()

    def set_curriculum(self, difficulty, max_qubits):
        print(f"--- CURRICULUM UPDATE: Difficulty={difficulty}, MaxQubits={max_qubits} ---")
        self.difficulty = difficulty
        self.max_qubits = max_qubits
        self._generate_pool()


class StaticCircuitGenerator:
    """Generates circuits from a fixed list for stable evaluation."""

    def __init__(self, circuits):
        self.circuits = circuits
        self.index = 0

    def generate(self):
        qc_pair = self.circuits[self.index]
        self.index = (self.index + 1) % len(self.circuits)
        return qc_pair
