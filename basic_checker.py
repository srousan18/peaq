# basic_checker.py

import gc
from qiskit import QuantumCircuit
from mqt.core.dd import DDPackage, build_functionality
from mqt.core.plugins.qiskit import qiskit_to_mqt

# Reset C++ backend periodically to prevent OOM in long RL training runs
RESET_INTERVAL = 1000


class IdentityKeeper:
    """
    DD-based equivalence checker that maintains a running decision diagram.

    Uses the alternating scheme: starts with Identity and applies gates from
    circuit G (left) and G'† (right inverse). If G ≡ G', the DD collapses
    back to Identity: G · I · G'† = I.

    Additions:
      - normalized trace score |Tr(D)| / 2^n
      - hypothetical one-step DD metrics for candidate actions
    """

    def __init__(self, max_qubits=20, dd_qubit_order=None):
        self.max_qubits = max_qubits
        # Logical circuit qubit -> DD level. Both circuit streams share this map.
        self.dd_qubit_order = None if dd_qubit_order is None else tuple(dd_qubit_order)

        # Instance-specific state (no globals) — safe for parallel RL envs
        self.dd_package = DDPackage(self.max_qubits)
        self.gate_cache = {}
        self.episode_count = 0

        self.current_dd = None
        self.identity_dd = None
        self.node_count = 0
        self.num_qubits = 0
        self.identity_size = 0
        self.current_trace_score = 1.0

        # mqt.core's trace() already returns Tr(D) / 2^n, so normalized_trace_abs() has
        # been dividing by 2^n twice (identity -> 2^-n). Kept as the default because the
        # submitted models were trained on that scale; fix_trace=True gives |Tr(D)| / 2^n.
        self.fix_trace = False
        # check_equivalence() is a structural identity test. Rounding (~1e-13) can keep two
        # weights of a node unmerged, so an identity DD is reported as different. With a
        # tolerance, also accept 1 - |Tr(D)| / 2^n <= identity_tolerance (as MQT QCEC does).
        self.identity_tolerance = None

    def check_and_reset_package(self):
        """Full teardown-rebuild of the C++ DD package."""
        self.episode_count += 1
        if self.episode_count < RESET_INTERVAL:
            return

        print("[System] Performing Local Memory Reset...", flush=True)

        for dd in self.gate_cache.values():
            self.dd_package.dec_ref_mat(dd)

        old_gate_cache = self.gate_cache
        old_current = self.current_dd
        old_identity = self.identity_dd

        self.gate_cache = {}
        self.current_dd = None
        self.identity_dd = None

        del old_gate_cache, old_current, old_identity
        gc.collect()

        old_pkg = self.dd_package
        self.dd_package = None
        del old_pkg
        gc.collect()

        self.dd_package = DDPackage(self.max_qubits)
        self.episode_count = 0

    def reset(self, num_qubits):
        """Resets the DD state for a new equivalence checking episode."""
        if self.dd_qubit_order is not None and sorted(self.dd_qubit_order) != list(range(num_qubits)):
            raise ValueError("dd_qubit_order must be a permutation of 0..num_qubits-1")
        self.num_qubits = num_qubits

        if self.current_dd is not None:
            self.dd_package.dec_ref_mat(self.current_dd)
            self.current_dd = None
        if self.identity_dd is not None:
            self.dd_package.dec_ref_mat(self.identity_dd)
            self.identity_dd = None

        self.dd_package.garbage_collect(force=True)
        self.check_and_reset_package()

        self.identity_dd = self.dd_package.identity()
        self.dd_package.inc_ref_mat(self.identity_dd)

        self.current_dd = self.identity_dd
        self.dd_package.inc_ref_mat(self.current_dd)

        self._update_stats()
        self.identity_size = self.node_count
        self.current_trace_score = self.normalized_trace_abs()

    def apply_gate_left(self, gate, qubit_indices):
        """Apply a gate from circuit G (left multiply): DD = gate · DD"""
        op_dd = self._get_gate_dd(gate, qubit_indices)

        new_dd = self.dd_package.matrix_multiply(op_dd, self.current_dd)
        self.dd_package.inc_ref_mat(new_dd)
        self.dd_package.dec_ref_mat(self.current_dd)

        if len(gate.params) > 0:
            self.dd_package.dec_ref_mat(op_dd)

        self.current_dd = new_dd
        self._update_stats()
        self.current_trace_score = self.normalized_trace_abs()

    def apply_gate_right_inverse(self, gate, qubit_indices):
        """Apply a gate from circuit G' as inverse (right multiply): DD = DD · gate†"""
        op_dd = self._get_gate_dd(gate, qubit_indices)

        op_inv_dd = self.dd_package.conjugate_transpose(op_dd)
        self.dd_package.inc_ref_mat(op_inv_dd)

        new_dd = self.dd_package.matrix_multiply(self.current_dd, op_inv_dd)
        self.dd_package.inc_ref_mat(new_dd)
        self.dd_package.dec_ref_mat(self.current_dd)
        self.dd_package.dec_ref_mat(op_inv_dd)

        if len(gate.params) > 0:
            self.dd_package.dec_ref_mat(op_dd)

        self.current_dd = new_dd
        self._update_stats()
        self.current_trace_score = self.normalized_trace_abs()

    def _get_gate_dd(self, gate, qubit_indices):
        """Build or retrieve a cached DD for a gate operation."""
        gate_name = gate.name
        qubits = tuple(qubit_indices)
        has_params = len(gate.params) > 0

        if not has_params:
            cache_key = (gate_name, qubits)
            if cache_key in self.gate_cache:
                return self.gate_cache[cache_key]

            op_dd = self._build_dd_from_scratch(gate, qubit_indices)
            self.gate_cache[cache_key] = op_dd
            return op_dd

        return self._build_dd_from_scratch(gate, qubit_indices)

    def _build_dd_from_scratch(self, gate, qubit_indices):
        """Build a gate DD via Qiskit → MQT IR → build_functionality pipeline."""
        qc_temp = QuantumCircuit(self.num_qubits)
        if self.dd_qubit_order is not None:
            qubit_indices = [self.dd_qubit_order[q] for q in qubit_indices]
        qc_temp.append(gate, qubit_indices)
        mqt_temp = qiskit_to_mqt(qc_temp)
        return build_functionality(mqt_temp, self.dd_package)

    def _update_stats(self):
        """Update the node count from the current DD."""
        size = self.current_dd.size
        self.node_count = size() if callable(size) else size

    @staticmethod
    def _to_python_complex(val):
        """Robust conversion for pybind-returned complex-like values."""
        try:
            return complex(val)
        except Exception:
            pass

        for real_name, imag_name in [("real", "imag"), ("r", "i")]:
            if hasattr(val, real_name) and hasattr(val, imag_name):
                try:
                    return complex(
                        float(getattr(val, real_name)),
                        float(getattr(val, imag_name)),
                    )
                except Exception:
                    pass

        try:
            return complex(float(val), 0.0)
        except Exception:
            return complex(0.0, 0.0)

    def normalized_trace_abs(self, dd=None):
        """
        Return |Tr(D)| / 2^n.
        Identity gives exactly 1.
        """
        target_dd = self.current_dd if dd is None else dd
        tr = self.dd_package.trace(target_dd, self.num_qubits)
        tr_c = self._to_python_complex(tr)
        if self.fix_trace:
            return abs(tr_c)
        return abs(tr_c) / float(2 ** self.num_qubits)

    def peek_gate_metrics(self, gate, qubit_indices, is_left):
        """
        Hypothetically apply one gate and return DD-side metrics.
        """
        import math

        pkg = self.dd_package
        current_nodes = self.node_count
        current_log_nodes = float(math.log1p(current_nodes))
        current_trace = self.current_trace_score

        op_dd = self._get_gate_dd(gate, qubit_indices)
        op_inv_dd = None
        new_dd = None

        try:
            if is_left:
                new_dd = pkg.matrix_multiply(op_dd, self.current_dd)
            else:
                op_inv_dd = pkg.conjugate_transpose(op_dd)
                pkg.inc_ref_mat(op_inv_dd)
                new_dd = pkg.matrix_multiply(self.current_dd, op_inv_dd)

            pkg.inc_ref_mat(new_dd)

            size = new_dd.size
            nodes_after = size() if callable(size) else size
            log_nodes_after = float(math.log1p(nodes_after))
            trace_after = self.normalized_trace_abs(new_dd)

            return {
                "nodes_after": float(nodes_after),
                "log_nodes_after": log_nodes_after,
                "delta_log_nodes": log_nodes_after - current_log_nodes,
                "trace_after": float(trace_after),
                "delta_trace": float(trace_after - current_trace),
            }

        finally:
            if new_dd is not None:
                pkg.dec_ref_mat(new_dd)
            if op_inv_dd is not None:
                pkg.dec_ref_mat(op_inv_dd)
            if len(gate.params) > 0:
                pkg.dec_ref_mat(op_dd)

    def check_equivalence(self):
        """Check if the current DD represents the identity matrix."""
        check = self.current_dd.is_identity
        is_equiv = check(up_to_global_phase=True) if callable(check) else check
        fidelity = 1.0 if is_equiv else 0.0
        if not is_equiv and self.identity_tolerance is not None:
            tr = self._to_python_complex(self.dd_package.trace(self.current_dd, self.num_qubits))
            fidelity = abs(tr)  # trace() is already normalized by 2^n
            is_equiv = 1.0 - fidelity <= self.identity_tolerance
        return is_equiv, fidelity
