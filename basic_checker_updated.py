
from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Iterable

from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.circuit.library import (
    CCXGate,
    CXGate,
    CZGate,
    CPhaseGate,
    DCXGate,
    ECRGate,
    HGate,
    IGate,
    PhaseGate,
    RXGate,
    RXXGate,
    RYGate,
    RYYGate,
    RZGate,
    RZXGate,
    RZZGate,
    SGate,
    SdgGate,
    SwapGate,
    SXGate,
    SXdgGate,
    TGate,
    TdgGate,
    U2Gate,
    UGate,
    XGate,
    XXMinusYYGate,
    XXPlusYYGate,
    YGate,
    ZGate,
    iSwapGate,
)
from mqt.core.dd import DDPackage, build_functionality
from mqt.core.plugins.qiskit import qiskit_to_mqt

RESET_INTERVAL = 1000


@dataclass(frozen=True)
class LinearOp:
    """Compact, environment-friendly representation of one MQT operation."""
    name: str
    targets: tuple[int, ...]
    controls: tuple[tuple[int, str], ...]   # (qubit, control_type)
    params: tuple[float, ...]
    raw: Any = None

    @property
    def used_qubits(self) -> tuple[int, ...]:
        return tuple(q for q, _ in self.controls) + self.targets


def _extract_params_mqt(op: Any) -> tuple[float, ...]:
    """
    Robustly extract parameters from an MQT Python operation.

    Different pybind versions may expose `parameter` as:
      - a property returning a scalar / iterable
      - a zero-argument callable
      - an indexed getter parameter(i)
    """
    if not hasattr(op, "parameter"):
        return ()

    param_obj = getattr(op, "parameter")

    if not callable(param_obj):
        try:
            return tuple(float(x) for x in param_obj)
        except TypeError:
            try:
                return (float(param_obj),)
            except Exception:
                return ()
        except Exception:
            return ()

    try:
        value = param_obj()
        if value is None:
            return ()
        if isinstance(value, (list, tuple)):
            return tuple(float(x) for x in value)
        return (float(value),)
    except TypeError:
        pass
    except Exception:
        return ()

    values: list[float] = []
    idx = 0
    while True:
        try:
            values.append(float(param_obj(idx)))
            idx += 1
        except Exception:
            break
    return tuple(values)


def mqt_to_linear_ops(qc_mqt: Iterable[Any], *, skip_non_unitary: bool = True,
                      skip_barriers: bool = True) -> list[LinearOp]:
    """Convert an MQT QuantumComputation into a flat list of LinearOp objects."""
    ops: list[LinearOp] = []
    for op in list(qc_mqt):
        if skip_non_unitary and hasattr(op, "is_unitary") and not op.is_unitary():
            continue
        if skip_barriers and getattr(op, "name", None) == "barrier":
            continue

        name = str(op.name)
        targets = tuple(int(q) for q in getattr(op, "targets", ()))
        controls = tuple(sorted(
            (int(c.qubit), str(c.type_).split('.')[-1]) for c in getattr(op, "controls", ())
        ))
        params = _extract_params_mqt(op)

        ops.append(LinearOp(
            name=name,
            targets=targets,
            controls=controls,
            params=params,
            raw=op,
        ))
    return ops


def infer_num_qubits(qc_like: Any, linear_ops: list[LinearOp] | None = None) -> int:
    """Best-effort qubit count detection across MQT/Qiskit/Python bindings."""
    attr_names = (
        "num_qubits",
        "nqubits",
        "numQubits",
        "get_nqubits",
        "getNqubits",
        "get_n_qubits",
    )
    for name in attr_names:
        if hasattr(qc_like, name):
            value = getattr(qc_like, name)
            try:
                return int(value() if callable(value) else value)
            except Exception:
                pass

    if linear_ops:
        max_q = -1
        for op in linear_ops:
            for q in op.used_qubits:
                max_q = max(max_q, int(q))
        if max_q >= 0:
            return max_q + 1

    raise ValueError("Could not infer the number of qubits.")


def _base_instruction_from_linear_op(op: LinearOp) -> Instruction:
    """Create the uncontrolled base Qiskit instruction for one LinearOp."""
    name = op.name
    p = op.params

    if name == "i":
        return IGate()
    if name == "h":
        return HGate()
    if name == "x":
        return XGate()
    if name == "y":
        return YGate()
    if name == "z":
        return ZGate()
    if name == "s":
        return SGate()
    if name == "sdg":
        return SdgGate()
    if name == "t":
        return TGate()
    if name == "tdg":
        return TdgGate()
    if name == "sx":
        return SXGate()
    if name == "sxdg":
        return SXdgGate()
    if name == "rx":
        return RXGate(p[0])
    if name == "ry":
        return RYGate(p[0])
    if name == "rz":
        return RZGate(p[0])
    if name == "p":
        return PhaseGate(p[0])
    if name == "u2":
        return U2Gate(p[0], p[1])
    if name == "u":
        return UGate(p[0], p[1], p[2])
    if name == "swap":
        return SwapGate()
    if name == "dcx":
        return DCXGate()
    if name == "ecr":
        return ECRGate()
    if name == "iswap":
        return iSwapGate()
    if name == "rxx":
        return RXXGate(p[0])
    if name == "ryy":
        return RYYGate(p[0])
    if name == "rzz":
        return RZZGate(p[0])
    if name == "rzx":
        return RZXGate(p[0])
    if name == "xx_minus_yy":
        return XXMinusYYGate(p[0], p[1])
    if name == "xx_plus_yy":
        return XXPlusYYGate(p[0], p[1])

    raise NotImplementedError(f"Unsupported gate for DD conversion: {op}")


def linear_op_to_qiskit(op: LinearOp) -> tuple[Instruction, list[int]]:
    """
    Convert one LinearOp to a Qiskit instruction plus ordered qargs.

    The order is controls first, then targets, which matches how
    qiskit.QuantumCircuit.append expects controlled gate operands.
    """
    ctrls = [q for q, ctrl_type in op.controls]
    ctrl_types = [ctrl_type for _, ctrl_type in op.controls]
    tgts = list(op.targets)

    normalized_ctrl_types = [str(ctrl_type).split('.')[-1] for ctrl_type in ctrl_types]
    if any(ctrl_type != "Pos" for ctrl_type in normalized_ctrl_types):
        raise NotImplementedError(f"Negative controls are not supported yet: {op}")

    if not ctrls:
        return _base_instruction_from_linear_op(op), tgts

    if op.name == "x" and len(ctrls) == 1 and len(tgts) == 1:
        return CXGate(), ctrls + tgts
    if op.name == "z" and len(ctrls) == 1 and len(tgts) == 1:
        return CZGate(), ctrls + tgts
    if op.name == "p" and len(ctrls) == 1 and len(tgts) == 1:
        return CPhaseGate(op.params[0]), ctrls + tgts
    if op.name == "x" and len(ctrls) == 2 and len(tgts) == 1:
        return CCXGate(), ctrls + tgts

    base = _base_instruction_from_linear_op(LinearOp(
        name=op.name,
        targets=op.targets,
        controls=(),
        params=op.params,
        raw=op.raw,
    ))
    return base.control(len(ctrls)), ctrls + tgts


class IdentityKeeper:
    """
    DD-based alternating checker core.

    Maintains a running decision diagram F and supports:
      - left application:   F <- G_i * F
      - right application:  F <- F * (G'_j)†
    """

    def __init__(self, max_qubits: int = 20, dd_qubit_order=None):
        self.max_qubits = max_qubits
        self.dd_qubit_order = None if dd_qubit_order is None else tuple(dd_qubit_order)
        self.dd_package = DDPackage(self.max_qubits)
        self.gate_cache: dict[tuple[Any, ...], Any] = {}
        self.episode_count = 0

        self.current_dd = None
        self.identity_dd = None
        self.node_count = 0
        self.num_qubits = max_qubits

    def check_and_reset_package(self) -> None:
        self.episode_count += 1
        if self.episode_count < RESET_INTERVAL:
            return

        print("[System] Performing local DD package reset...", flush=True)

        for dd in self.gate_cache.values():
            self.dd_package.dec_ref_mat(dd)

        old_cache = self.gate_cache
        old_current = self.current_dd
        old_identity = self.identity_dd

        self.gate_cache = {}
        self.current_dd = None
        self.identity_dd = None

        del old_cache, old_current, old_identity
        gc.collect()

        old_pkg = self.dd_package
        self.dd_package = None
        del old_pkg
        gc.collect()

        self.dd_package = DDPackage(self.max_qubits)
        self.episode_count = 0

    def reset(self, num_qubits: int) -> None:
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

    def is_identity(self) -> bool:
        check = self.current_dd.is_identity
        return check(up_to_global_phase=True) if callable(check) else bool(check)

    def apply_gate_left(self, gate: LinearOp) -> None:
        op_dd = self._get_gate_dd(gate)

        new_dd = self.dd_package.matrix_multiply(op_dd, self.current_dd)
        self.dd_package.inc_ref_mat(new_dd)
        self.dd_package.dec_ref_mat(self.current_dd)

        self.current_dd = new_dd
        self._update_stats()

    def apply_gate_right_inverse(self, gate: LinearOp) -> None:
        op_dd = self._get_gate_dd(gate)

        op_inv_dd = self.dd_package.conjugate_transpose(op_dd)
        self.dd_package.inc_ref_mat(op_inv_dd)

        new_dd = self.dd_package.matrix_multiply(self.current_dd, op_inv_dd)
        self.dd_package.inc_ref_mat(new_dd)
        self.dd_package.dec_ref_mat(self.current_dd)
        self.dd_package.dec_ref_mat(op_inv_dd)

        self.current_dd = new_dd
        self._update_stats()

    def peek_left_size(self, gate: LinearOp) -> int:
        op_dd = self._get_gate_dd(gate)
        new_dd = self.dd_package.matrix_multiply(op_dd, self.current_dd)
        self.dd_package.inc_ref_mat(new_dd)
        size = new_dd.size() if callable(new_dd.size) else new_dd.size
        self.dd_package.dec_ref_mat(new_dd)
        return int(size)

    def peek_right_size(self, gate: LinearOp) -> int:
        op_dd = self._get_gate_dd(gate)
        op_inv_dd = self.dd_package.conjugate_transpose(op_dd)
        self.dd_package.inc_ref_mat(op_inv_dd)
        new_dd = self.dd_package.matrix_multiply(self.current_dd, op_inv_dd)
        self.dd_package.inc_ref_mat(new_dd)
        size = new_dd.size() if callable(new_dd.size) else new_dd.size
        self.dd_package.dec_ref_mat(new_dd)
        self.dd_package.dec_ref_mat(op_inv_dd)
        return int(size)

    def _cache_key(self, gate: LinearOp) -> tuple[Any, ...]:
        return (gate.name, gate.controls, gate.targets, gate.params)

    def _get_gate_dd(self, gate: LinearOp):
        key = self._cache_key(gate)
        if key in self.gate_cache:
            return self.gate_cache[key]

        op_dd = self._build_dd_from_linear_op(gate)
        self.gate_cache[key] = op_dd
        return op_dd

    def _build_dd_from_linear_op(self, gate: LinearOp):
        instruction, qargs = linear_op_to_qiskit(gate)
        if self.dd_qubit_order is not None:
            qargs = [self.dd_qubit_order[q] for q in qargs]
        qc_temp = QuantumCircuit(self.num_qubits)
        qc_temp.append(instruction, qargs)
        mqt_temp = qiskit_to_mqt(qc_temp)
        return build_functionality(mqt_temp, self.dd_package)

    def _update_stats(self) -> None:
        size = self.current_dd.size
        self.node_count = int(size() if callable(size) else size)

    def check_equivalence(self) -> tuple[bool, float]:
        is_equiv = self.is_identity()
        fidelity = 1.0 if is_equiv else 0.0
        return is_equiv, fidelity
