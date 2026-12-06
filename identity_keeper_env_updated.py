
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import graphviz
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from mqt.core import load

from basic_checker_updated import IdentityKeeper, LinearOp, infer_num_qubits, mqt_to_linear_ops

GATE_MAP = {
    "i": 1,
    "h": 2,
    "x": 3,
    "y": 4,
    "z": 5,
    "cx": 6,
    "cz": 7,
    "swap": 8,
    "rx": 9,
    "ry": 10,
    "rz": 11,
    "t": 12,
    "tdg": 13,
    "s": 14,
    "sdg": 15,
    "sx": 16,
    "sxdg": 17,
    "p": 18,
    "ccx": 19,
    "rzz": 20,
    "u": 21,
    "u2": 22,
    "rxx": 23,
    "ryy": 24,
    "rzx": 25,
    "dcx": 26,
    "ecr": 27,
    "iswap": 28,
    "xx_minus_yy": 29,
    "xx_plus_yy": 30,
}

INVERSE_NAME = {
    "i": "i",
    "h": "h",
    "x": "x",
    "y": "y",
    "z": "z",
    "cx": "cx",
    "cz": "cz",
    "swap": "swap",
    "s": "sdg",
    "sdg": "s",
    "t": "tdg",
    "tdg": "t",
    "sx": "sxdg",
    "sxdg": "sx",
    "ccx": "ccx",
    "rx": "rx",
    "ry": "ry",
    "rz": "rz",
    "p": "p",
    "rxx": "rxx",
    "ryy": "ryy",
    "rzz": "rzz",
    "rzx": "rzx",
    "u": "u",
    "u2": "u2",
    "dcx": "dcx",
    "ecr": "ecr",
    "iswap": "iswap",
    "xx_minus_yy": "xx_minus_yy",
    "xx_plus_yy": "xx_plus_yy",
}


def reorder_operations(ops: list, num_qubits: int) -> list:
    """Port of mqt-core's CircuitOptimizer::reorderOperations, which MQT QCEC applies by
    default (its Python bindings do not expose it). Each sweep visits the qubits from the
    highest index to the lowest; a qubit emits its next operation if that operation is also
    the next one on every other qubit it acts on. Barriers are dropped."""
    per_qubit = [[] for _ in range(num_qubits)]
    used = []
    for k, op in enumerate(ops):
        qs = sorted(int(q) for q in op.get_used_qubits())
        used.append(qs)
        for q in qs:
            per_qubit[q].append(k)
    pos = [0] * num_qubits
    out = []
    done = False
    while not done:
        done = True
        for q in range(num_qubits - 1, -1, -1):
            if pos[q] == len(per_qubit[q]):
                continue
            done = False
            k = per_qubit[q][pos[q]]
            if ops[k].name == "barrier":
                pos[q] += 1
                continue
            if any(per_qubit[b][pos[b]] != k for b in used[k] if b != q):
                continue
            out.append(ops[k])
            for b in used[k]:
                pos[b] += 1
    return out


@dataclass
class LinearBoard:
    ops: list[LinearOp]
    num_qubits: int
    idx: int = 0

    def is_empty(self) -> bool:
        return self.idx >= len(self.ops)

    def current(self) -> LinearOp | None:
        return None if self.is_empty() else self.ops[self.idx]

    def advance(self, n: int = 1) -> None:
        self.idx = min(self.idx + n, len(self.ops))

    def remaining(self) -> int:
        return len(self.ops) - self.idx

    def peek(self, width: int) -> list[LinearOp]:
        return self.ops[self.idx:self.idx + width]


def linear_ops_equal(op1: LinearOp | None, op2: LinearOp | None) -> bool:
    if op1 is None or op2 is None:
        return False
    return (
        op1.name == op2.name
        and op1.targets == op2.targets
        and op1.controls == op2.controls
        and len(op1.params) == len(op2.params)
        and np.allclose(op1.params, op2.params, atol=1e-9, rtol=0.0)
    )


def linear_ops_inverse_compatible(op1: LinearOp | None, op2: LinearOp | None) -> bool:
    """Cheap feature, not used for exact cancellation."""
    if op1 is None or op2 is None:
        return False
    if op1.targets != op2.targets or op1.controls != op2.controls:
        return False
    if INVERSE_NAME.get(op1.name) != op2.name:
        return False
    if op1.name in {"rx", "ry", "rz", "p", "rxx", "ryy", "rzz", "rzx"} and len(op1.params) == len(op2.params):
        return np.allclose(np.array(op1.params), -np.array(op2.params), atol=1e-8, rtol=0.0)
    return linear_ops_equal(op1, op2)


class IdentityKeeperEnv(gym.Env):
    """
    MQT-linear alternating-check environment.

    Action space:
      0 -> apply the next op from the left circuit
      1 -> apply the next op from the right circuit as inverse
    """
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        qc_g: Any,
        qc_gp: Any,
        sequence_window: int = 4,
        max_steps: int = 200,
        dd_limit: int = 20000,
        reorder_mqt: bool = False,
        auto_cancel_identity_matches: bool = True,
        dd_qubit_order=None,
    ):
        super().__init__()
        self.sequence_window = sequence_window
        self.max_steps = max_steps
        self.dd_limit = dd_limit
        self.reorder_mqt = reorder_mqt
        self.auto_cancel_identity_matches = auto_cancel_identity_matches

        self.qc_g_template = self._prepare_mqt_circuit(qc_g)
        self.qc_gp_template = self._prepare_mqt_circuit(qc_gp)

        self.left_template_ops = mqt_to_linear_ops(self._op_sequence(self.qc_g_template))
        self.right_template_ops = mqt_to_linear_ops(self._op_sequence(self.qc_gp_template))

        self.num_qubits = max(
            infer_num_qubits(self.qc_g_template, self.left_template_ops),
            infer_num_qubits(self.qc_gp_template, self.right_template_ops),
        )

        self.max_operands = 3
        self.op_feature_dim = 1 + 1 + 1 + self.max_operands + 1  # gate_id, nctrl, ntgt, q0-q2, has_params
        self.global_feature_dim = 8

        self.keeper = IdentityKeeper(
            max_qubits=max(20, self.num_qubits), dd_qubit_order=dd_qubit_order,
        )
        self.action_space = spaces.Discrete(2)

        self.observation_space = spaces.Dict({
            "boards": spaces.Box(
                low=0.0,
                high=1e6,
                shape=(2, self.sequence_window, self.op_feature_dim),
                dtype=np.float32,
            ),
            "global": spaces.Box(
                low=-1e6,
                high=1e6,
                shape=(self.global_feature_dim,),
                dtype=np.float32,
            ),
        })

    def _prepare_mqt_circuit(self, circuit_like: Any):
        return load(circuit_like)

    def _op_sequence(self, qc_mqt) -> list:
        """The circuit's operations in circuit order, or with reorder_mqt as MQT QCEC applies them."""
        ops = list(qc_mqt)
        return reorder_operations(ops, infer_num_qubits(qc_mqt)) if self.reorder_mqt else ops

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.board_left = LinearBoard(list(self.left_template_ops), self.num_qubits)
        self.board_right = LinearBoard(list(self.right_template_ops), self.num_qubits)

        self.initial_left_count = len(self.board_left.ops)
        self.initial_right_count = len(self.board_right.ops)

        self.keeper.reset(self.num_qubits)
        self.steps = 0
        self.prev_nodes = self.keeper.node_count
        self.max_nodes_peak = self.keeper.node_count

        if self.auto_cancel_identity_matches:
            self._auto_fast_forward_identity_matches()

        return self._get_obs(), {}

    def step(self, action: int):
        self.steps += 1
        terminated = False
        truncated = False
        info: dict[str, Any] = {}

        if self.board_left.is_empty() and self.board_right.is_empty():
            is_equiv, _ = self.keeper.check_equivalence()
            info["result"] = "solved" if is_equiv else "failed"
            info["is_equivalent"] = is_equiv
            info["max_nodes_peak"] = self.max_nodes_peak
            return self._get_obs(), 0.0, True, False, info

        executed = False

        if action == 0 and not self.board_left.is_empty():
            op = self.board_left.current()
            # print("left", op)
            assert op is not None
            self.keeper.apply_gate_left(op)
            self.board_left.advance()
            executed = True
        elif action == 1 and not self.board_right.is_empty():
            op = self.board_right.current()
            # print("right", op)
            assert op is not None
            self.keeper.apply_gate_right_inverse(op)
            self.board_right.advance()
            executed = True

        if self.auto_cancel_identity_matches:
            self._auto_fast_forward_identity_matches()

        current_nodes = self.keeper.node_count
        self.max_nodes_peak = max(self.max_nodes_peak, current_nodes)

        if executed:
            prev_log = np.log1p(self.prev_nodes)
            curr_log = np.log1p(current_nodes)
            step_reward = (prev_log - curr_log) * 5.0

            distance_from_identity = max(0, current_nodes - self.keeper.identity_size)
            identity_tax = (-np.log1p(distance_from_identity) * 0.5) / max(self.num_qubits, 1)
            progress_reward = 0.5

            reward = float(step_reward + identity_tax + progress_reward)
        else:
            reward = -0.5

        self.prev_nodes = current_nodes

        is_done_processing = self.board_left.is_empty() and self.board_right.is_empty()
        is_equiv = False
        if is_done_processing:
            is_equiv, _ = self.keeper.check_equivalence()

        if current_nodes == 1 and not is_done_processing:
            reward += 10.0

        if is_equiv and is_done_processing:
            peak_tax = np.log10(self.max_nodes_peak + 1) * 8.0
            reward += -float(peak_tax)
            terminated = True
            info["result"] = "solved"
            info["is_equivalent"] = True
        elif is_done_processing and not is_equiv:
            terminated = True
            info["result"] = "failed"
            info["is_equivalent"] = False
        elif current_nodes > self.dd_limit:
            reward -= 10.0
            terminated = True
            info["result"] = "exploded"
            info["is_equivalent"] = False
        elif self.steps >= self.max_steps:
            truncated = True
            info["result"] = "timeout"
            info["is_equivalent"] = False

        if terminated or truncated:
            info["max_nodes_peak"] = self.max_nodes_peak

        return self._get_obs(), reward, terminated, truncated, info

    def _auto_fast_forward_identity_matches(self) -> None:
        """
        Mimic the MQT alternating checker optimization:
        when the current DD is identity and the next left/right ops are identical,
        cancel them by advancing both streams without constructing new DDs.
        """
        while (
            self.keeper.is_identity()
            and not self.board_left.is_empty()
            and not self.board_right.is_empty()
            and linear_ops_equal(self.board_left.current(), self.board_right.current())
        ):
            self.board_left.advance()
            self.board_right.advance()

    def _encode_op_window(self, ops: list[LinearOp]) -> np.ndarray:
        obs = np.zeros((self.sequence_window, self.op_feature_dim), dtype=np.float32)

        for i, op in enumerate(ops[:self.sequence_window]):
            operands = [q for q, _ in op.controls] + list(op.targets)
            operands = operands[:self.max_operands]

            obs[i, 0] = float(GATE_MAP.get(op.name, 99))
            obs[i, 1] = float(len(op.controls))
            obs[i, 2] = float(len(op.targets))
            for j, q in enumerate(operands):
                obs[i, 3 + j] = float(q + 1)
            obs[i, 3 + self.max_operands] = 1.0 if op.params else 0.0

        return obs

    def _get_obs(self):
        left_window = self.board_left.peek(self.sequence_window)
        right_window = self.board_right.peek(self.sequence_window)

        boards = np.stack([
            self._encode_op_window(left_window),
            self._encode_op_window(right_window),
        ])

        current_size = self.keeper.node_count
        left_remaining = self.board_left.remaining()
        right_remaining = self.board_right.remaining()
        total_remaining = left_remaining + right_remaining
        gate_ratio = (left_remaining / total_remaining) if total_remaining > 0 else 0.5

        left_current = self.board_left.current()
        right_current = self.board_right.current()

        peek_left = current_size
        if left_current is not None:
            try:
                peek_left = self.keeper.peek_left_size(left_current)
            except Exception:
                peek_left = current_size

        peek_right = current_size
        if right_current is not None:
            try:
                peek_right = self.keeper.peek_right_size(right_current)
            except Exception:
                peek_right = current_size

        identical_next = 1.0 if linear_ops_equal(left_current, right_current) else 0.0
        inverse_next = 1.0 if linear_ops_inverse_compatible(left_current, right_current) else 0.0

        global_feat = np.array([
            np.log1p(current_size),
            float(left_remaining),
            float(right_remaining),
            np.log1p(peek_left),
            np.log1p(peek_right),
            np.log1p(peek_left) - np.log1p(peek_right),
            gate_ratio,
            identical_next if self.keeper.is_identity() else inverse_next,
        ], dtype=np.float32)

        return {"boards": boards, "global": global_feat}

    def action_masks(self):
        return [
            not self.board_left.is_empty(),
            not self.board_right.is_empty(),
        ]

    def close(self):
        self.board_left = None
        self.board_right = None
        self.keeper = None

    def render_dd(self, filename: str = "final_dd"):
        print(f"Exporting DD to {filename}...")
        try:
            graphviz.Source(self.keeper.current_dd.to_dot(edge_labels=True)).render(
                filename, format="png", cleanup=True
            )
        except Exception as exc:
            print(f"Failed to render DD: {exc}")
