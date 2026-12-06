# identity_keeper_env.py
"""
Peak-aware, cleaner-observation version of the IdentityKeeperEnv.

Main changes vs. the previous version:
  1. Removed redundant board features:
       - no more trace_after when current_trace is already global
       - no more log_nodes_after when current_log_nodes is already global
  2. Removed mixed heuristic feature:
       - old: delta_trace + 0.25 * inverse_flag
       - new: delta_trace and exact_inverse_match are separate facts
  3. Added peak-aware action feature:
       - delta_peak_if_taken = max(0, log_nodes_after - log_peak_so_far)
  4. Added simple cross-frontier matching features per candidate:
       - same_qubits_on_other_side
       - same_gate_type_on_other_side
       - param_inverse_distance
  5. Replaced the step reward with a peak-aware reward aligned with:
       - minimize peak DD nodes
       - solve equivalence
       - avoid unnecessary steps
"""

import math
import graphviz
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from qiskit.converters import circuit_to_dag
from basic_checker import IdentityKeeper

# Maps gate name -> inverse gate name for cross-frontier matching.
# Maps gate name -> the gate that cancels it in the alternating scheme.
# In the alternating scheme the right circuit is applied as gate†, so
# g (left) cancels h (right) iff g · h† = I, i.e. g = h.
# Self-inverse gates satisfy gate† = gate, so they map to themselves.
# Non-self-inverse gates also map to themselves for the same reason —
# the dagger is already handled by apply_gate_right_inverse.
INVERSE_MAP = {
    "h": "h", "x": "x", "y": "y", "z": "z",
    "cx": "cx", "cz": "cz", "swap": "swap",
    "s": "s", "sdg": "sdg", "t": "t", "tdg": "tdg",
    "sx": "sx", "sxdg": "sxdg", "ccx": "ccx",
    "rx": "rx", "ry": "ry", "rz": "rz", "p": "p", "rzz": "rzz",
    "ecr": "ecr", "rxx": "rxx",
}

PARAMETRIC_ROTATIONS = {"rx", "ry", "rz", "p", "rzz", "rxx"}

# Reward coefficients (magnitudes; signs are applied in step()). Override any
# subset through IdentityKeeperEnv(reward_weights={...}) for sensitivity runs.
DEFAULT_REWARD_WEIGHTS = {
    "w_peak": 4.0,           # step: -w_peak * delta_peak
    "w_growth": 0.25,        # step: -w_growth * max(0, growth)
    "w_shrink": 1.0,         # step: +w_shrink * shrink
    "w_trace": 0.75,         # step: +w_trace * safe_trace
    "step_cost": 0.01,       # step: -step_cost
    "trace_gate": 2.0,       # safe_trace = delta_trace * exp(-trace_gate * delta_peak)
    "identity_bonus": 2.0,   # DD reaches identity while gates remain
    "solve_bonus": 20.0,     # solved: +solve_bonus - terminal_peak * log(1+P) - step_frac * t/T
    "terminal_peak": 3.0,    # solved and failed/exploded branches
    "step_frac": 0.5,
    "fail_penalty": 20.0,    # failed/exploded: -fail_penalty - terminal_peak * log(1+P)
    "timeout_penalty": 10.0,  # timeout: -timeout_penalty - timeout_peak * log(1+P)
    "timeout_peak": 2.0,
}


def _angle_mod_distance(x: float) -> float:
    """Distance of angle x to 0 modulo 2π, normalized to [0, 1]."""
    two_pi = 2.0 * math.pi
    wrapped = (float(x) + math.pi) % two_pi - math.pi
    return abs(wrapped) / math.pi


def _param_inverse_distance(src_node, other_node) -> float:
    """
    Parameter compatibility distance for same-gate matching in the alternating scheme.

    In the alternating scheme the right gate is applied as gate†, so
    rx(θ_left) cancels rx(θ_right) iff θ_left = θ_right (not θ_left + θ_right = 0).
    Returns distance of |θ_left - θ_right| mod 2π, normalized to [0, 1].
    0 means exact cancellation candidate; 1 means maximally incompatible.

    Returns 1.0 when no meaningful parameter comparison is available.
    """
    if src_node.name not in PARAMETRIC_ROTATIONS:
        return 0.0
    if other_node is None or other_node.name not in PARAMETRIC_ROTATIONS:
        return 1.0
    if len(src_node.op.params) == 0 or len(other_node.op.params) == 0:
        return 1.0
    if len(src_node.op.params) != len(other_node.op.params):
        return 1.0

    distances = []
    for a, b in zip(src_node.op.params, other_node.op.params):
        try:
            distances.append(_angle_mod_distance(float(a) - float(b)))
        except Exception:
            # Symbolic parameters or unsupported objects: mark as unknown/high distance.
            distances.append(1.0)
    return float(np.mean(distances)) if distances else 1.0


class DAGBoard:
    def __init__(self, qc):
        self.dag = circuit_to_dag(qc)
        self.num_qubits = qc.num_qubits
        self.qubit_to_index = {bit: i for i, bit in enumerate(qc.qubits)}

    def _gate_features(self, name):
        # returns (is_clifford, is_parameterized, is_multi_qubit[unused], rotation_axis)
        # rotation_axis: 0=None/Mixed, 1=X, 2=Y, 3=Z
        features = {
            "h": (1, 0, 0, 0),
            "x": (1, 0, 0, 1),
            "y": (1, 0, 0, 2),
            "z": (1, 0, 0, 3),
            "cx": (1, 0, 1, 1),
            "cz": (1, 0, 1, 3),
            "swap": (1, 0, 1, 0),
            "rx": (0, 1, 0, 1),
            "ry": (0, 1, 0, 2),
            "rz": (0, 1, 0, 3),
            "t": (0, 0, 0, 3),
            "tdg": (0, 0, 0, 3),
            "s": (1, 0, 0, 3),
            "sdg": (1, 0, 0, 3),
            "sx": (1, 0, 0, 1),
            "sxdg": (1, 0, 0, 1),
            "p": (0, 1, 0, 3),
            "ccx": (1, 0, 1, 1),
            "rzz": (0, 1, 1, 3),
            # native 2q gates of other architectures (IBM Eagle / OQC, IonQ); never seen
            # in training, so these only matter for the transfer evaluation
            "ecr": (1, 0, 1, 0),
            "rxx": (0, 1, 1, 1),
        }
        return features.get(name, (0, 0, 0, 0))

    def get_observation(self, width, max_arity, n_cols):
        """
        Board columns:
          0  is_clifford
          1  is_parameterized
          2  rotation_axis normalized to [0, 1]
          3  arity normalized by max_arity
          4  q0 normalized, 0 means padding
          5  q1 normalized, 0 means padding
          6  q2 normalized, 0 means padding
          7  delta_log_growth = log_after - current_log. Positive means growth.
          8  delta_peak_if_taken = max(0, log_after - log_peak_so_far)
          9  delta_trace
          10 exact_same_gate_match (cancellation counterpart in alternating scheme)
          11 same_qubits_on_other_side
          12 same_gate_type_on_other_side
          13 param_inverse_distance; 0 good, 1 bad/unknown
        """
        obs = np.zeros((width, n_cols), dtype=np.float32)
        front_layer = self.dag.front_layer()
        valid_nodes = []
        # print("front_layer: ", front_layer)
        for idx, node in enumerate(front_layer):
            if idx >= width:
                break
            if node.name in ("barrier", "measure"):
                continue

            valid_nodes.append(node)
            c, p, _, r = self._gate_features(node.name)
            obs[idx, 0] = c
            obs[idx, 1] = p
            obs[idx, 2] = r / 3.0
            obs[idx, 3] = min(len(node.qargs), max_arity) / float(max_arity)

            denom = float(self.num_qubits + 1)
            for i, q in enumerate(node.qargs):
                if i < max_arity:
                    obs[idx, 4 + i] = (self.qubit_to_index[q] + 1) / denom

            # Default for parameter distance: unknown/high distance unless filled later.
            obs[idx, 13] = 1.0

        return obs, valid_nodes

    def is_empty(self):
        return len(self.dag.op_nodes()) == 0


class IdentityKeeperEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        qc_g,
        qc_gp,
        max_action_slots=10,
        max_steps=200,
        dd_limit=20000,
        auto_ff=False,
        max_peek_gates=4,
        disabled_cols=frozenset(),
        disabled_globals=frozenset(),
        reward_weights=None,
        fix_trace=False,
        identity_tolerance=None,
        dd_qubit_order=None,
    ):
        super().__init__()
        # Keep auto_ff disabled in training unless explicitly enabled by caller.
        self.auto_ff = auto_ff
        self.qc_g_template = qc_g
        self.qc_gp_template = qc_gp
        self.max_action_slots = max_action_slots
        self.max_steps = max_steps
        self.dd_limit = dd_limit
        self.max_peek_gates = max_peek_gates
        self.disabled_cols = frozenset(disabled_cols)
        # Global-context indices zeroed for ablations (e.g. 11, 12 = peek summaries).
        self.disabled_globals = frozenset(disabled_globals)
        unknown = set(reward_weights or {}) - set(DEFAULT_REWARD_WEIGHTS)
        if unknown:
            raise ValueError(f"unknown reward weights: {sorted(unknown)}")
        self.reward_weights = {**DEFAULT_REWARD_WEIGHTS, **(reward_weights or {})}

        self.board_width = max_action_slots
        self.max_gate_arity = 3
        self.board_n_cols = 14
        self.global_n_cols = 13

        max_q = max(20, self.qc_g_template.num_qubits, self.qc_gp_template.num_qubits)
        self.keeper = IdentityKeeper(max_qubits=max_q, dd_qubit_order=dd_qubit_order)
        self.keeper.fix_trace = fix_trace  # see IdentityKeeper.__init__
        self.keeper.identity_tolerance = identity_tolerance
        self.action_space = spaces.Discrete(2 * self.board_width)

        board_shape = (2, self.board_width, self.board_n_cols)
        # Global feature layout:
        #  0 current log DD nodes
        #  1 log peak DD nodes so far
        #  2 last growth = current_log - previous_log. Positive means growth.
        #  3 current normalized trace score
        #  4 last delta trace
        #  5 left_remaining normalized by initial_total_gates
        #  6 right_remaining normalized by initial_total_gates
        #  7 step_progress = steps / max_steps
        #  8 previous_side (-1 none, 0 left, 1 right)
        #  9 inverse_matches normalized by frontier width
        # 10 overlap_score
        # 11 best_delta_peak_available, lower is better
        # 12 best_delta_trace_available, higher is better
        self.observation_space = spaces.Dict({
            "boards": spaces.Box(low=-np.inf, high=np.inf, shape=board_shape, dtype=np.float32),
            "global": spaces.Box(low=-np.inf, high=np.inf, shape=(self.global_n_cols,), dtype=np.float32),
        })

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.board_left = DAGBoard(self.qc_g_template)
        self.board_right = DAGBoard(self.qc_gp_template)
        self.keeper.reset(self.qc_g_template.num_qubits)
        self.steps = 0
        self.prev_nodes = self.keeper.node_count
        self.prev_log_nodes = np.log1p(self.keeper.node_count)
        self.prev_trace_score = self.keeper.current_trace_score
        self.max_nodes_peak = self.keeper.node_count
        self.prev_side = -1.0
        self.initial_total_gates = max(
            1,
            len(self.board_left.dag.op_nodes()) + len(self.board_right.dag.op_nodes()),
        )
        if self.auto_ff:
            self._auto_fast_forward()
        # self.board_left.dag.draw().save("graph_state_3q_initial_board_left.png")
        # self.board_right.dag.draw().save("graph_state_3q_initial_board_right.png")    
        return self._get_obs(), {}

    def step(self, action):
        self.steps += 1
        terminated = False
        truncated = False
        info = {}

        if self.board_left.is_empty() and self.board_right.is_empty():
            is_equiv, _ = self.keeper.check_equivalence()
            info["result"] = "solved" if is_equiv else "failed"
            info["is_equivalent"] = is_equiv
            info["max_nodes_peak"] = self.max_nodes_peak
            return self._get_obs(), 0.0, True, False, info

        before_log = float(np.log1p(self.keeper.node_count))
        before_peak_log = float(np.log1p(self.max_nodes_peak))
        before_trace = float(self.keeper.current_trace_score)

        is_left = action < self.board_width
        idx = action if is_left else action - self.board_width
        executed = False

        if is_left:
            if idx < len(self.valid_left):
                node = self.valid_left[idx]
                q_indices = [self.board_left.qubit_to_index[q] for q in node.qargs]
                self.keeper.apply_gate_left(node.op, q_indices)
                self.board_left.dag.remove_op_node(node)
                executed = True
                self.prev_side = 0.0
                # self.board_left.dag.draw().save(f"board_left_{self.steps}.png")
        else:
            if idx < len(self.valid_right):
                node = self.valid_right[idx]
                q_indices = [self.board_right.qubit_to_index[q] for q in node.qargs]
                self.keeper.apply_gate_right_inverse(node.op, q_indices)
                self.board_right.dag.remove_op_node(node)
                executed = True
                self.prev_side = 1.0
                # self.board_right.dag.draw().save(f"board_right_{self.steps}.png")

        if self.auto_ff:
            self._auto_fast_forward()

        current_nodes = self.keeper.node_count
        current_log = float(np.log1p(current_nodes))
        current_trace = float(self.keeper.current_trace_score)
        self.max_nodes_peak = max(self.max_nodes_peak, current_nodes)

        rw = self.reward_weights
        if executed:
            growth = current_log - before_log
            shrink = max(0.0, before_log - current_log)
            delta_peak = max(0.0, current_log - before_peak_log)
            delta_trace = current_trace - before_trace

            # Safety-gated trace: trace gains are useful only if they do not buy
            # too much new peak. Trace losses are always penalized.
            if delta_trace > 0.0:
                safe_trace = delta_trace * math.exp(-rw["trace_gate"] * delta_peak)
            else:
                safe_trace = delta_trace

            # Peak-aware reward aligned with the benchmark objective.
            reward = (
                -rw["w_peak"] * delta_peak              # primary objective: avoid new peak
                - rw["w_growth"] * max(0.0, growth)     # discourage ordinary growth too
                + rw["w_shrink"] * shrink               # reward actual shrinking
                + rw["w_trace"] * safe_trace            # mathematical guidance, guarded
                - rw["step_cost"]                       # small step cost
            )
        else:
            reward = -0.5

        self.prev_nodes = current_nodes
        self.prev_log_nodes = current_log
        self.prev_trace_score = current_trace

        is_equiv = False
        is_done_processing = self.board_left.is_empty() and self.board_right.is_empty()
        if is_done_processing:
            is_equiv, _ = self.keeper.check_equivalence()

        if current_nodes == 1 and not is_done_processing:
            # Small bonus for reaching the identity early, but not large enough to
            # dominate the final solve objective.
            reward += rw["identity_bonus"]

        if is_equiv and is_done_processing:
            peak_log = float(np.log1p(self.max_nodes_peak))
            step_frac = self.steps / max(1, self.max_steps)
            reward += rw["solve_bonus"] - rw["terminal_peak"] * peak_log - rw["step_frac"] * step_frac
            terminated = True
            info["result"] = "solved"
            info["is_equivalent"] = True
        elif is_done_processing and not is_equiv:
            peak_log = float(np.log1p(self.max_nodes_peak))
            reward -= rw["fail_penalty"] + rw["terminal_peak"] * peak_log
            terminated = True
            info["result"] = "failed"
            info["is_equivalent"] = False
        elif current_nodes > self.dd_limit:
            peak_log = float(np.log1p(self.max_nodes_peak))
            reward -= rw["fail_penalty"] + rw["terminal_peak"] * peak_log
            terminated = True
            info["result"] = "exploded"
            info["is_equivalent"] = False
        elif self.steps >= self.max_steps:
            peak_log = float(np.log1p(self.max_nodes_peak))
            reward -= rw["timeout_penalty"] + rw["timeout_peak"] * peak_log
            truncated = True
            info["result"] = "timeout"
            info["is_equivalent"] = False

        if terminated or truncated:
            info["max_nodes_peak"] = self.max_nodes_peak

        return self._get_obs(), float(reward), terminated, truncated, info

    def _peek_dd_metrics(self, valid_gates, board, is_left):
        results = []
        current_log = float(np.log1p(self.keeper.node_count))
        peak_log = float(np.log1p(self.max_nodes_peak))

        for i, gate in enumerate(valid_gates):
            q_idx = [board.qubit_to_index[q] for q in gate.qargs]
            try:
                metrics = self.keeper.peek_gate_metrics(gate.op, q_idx, is_left=is_left)
                metrics["index"] = i
            except Exception:
                metrics = {
                    "index": i,
                    "nodes_after": float(self.keeper.node_count),
                    "log_nodes_after": current_log,
                    "delta_log_nodes": 0.0,
                    "trace_after": float(self.keeper.current_trace_score),
                    "delta_trace": 0.0,
                }

            # Re-orient this feature so positive = growth. This is easier to
            # interpret together with delta_peak_if_taken.
            log_after = float(metrics["log_nodes_after"])
            metrics["delta_log_growth"] = log_after - current_log
            metrics["delta_peak_if_taken"] = max(0.0, log_after - peak_log)
            results.append(metrics)
        return results

    def _match_features(self, valid_src, src_board, valid_other, other_board):
        other_by_qubits = {}
        other_gate_names = set()
        other_exact = set()

        for node in valid_other:
            qt = tuple(other_board.qubit_to_index[q] for q in node.qargs)
            other_by_qubits.setdefault(qt, []).append(node)
            other_gate_names.add(node.name)
            other_exact.add((node.name, qt, tuple(node.op.params)))

        features = []
        for node in valid_src:
            qt = tuple(src_board.qubit_to_index[q] for q in node.qargs)
            inv_name = INVERSE_MAP.get(node.name)

            same_qubits = 1.0 if qt in other_by_qubits else 0.0
            same_gate_type = 1.0 if node.name in other_gate_names else 0.0
            exact_inverse = 0.0
            param_dist = 1.0

            if inv_name is not None:
                if (inv_name, qt, tuple(node.op.params)) in other_exact:
                    exact_inverse = 1.0
                    param_dist = 0.0
                elif qt in other_by_qubits:
                    candidates = [o for o in other_by_qubits[qt] if o.name == inv_name]
                    if candidates:
                        param_dist = min(_param_inverse_distance(node, o) for o in candidates)
                        # For non-parametric inverse gates, distance 0 means exact structural inverse.
                        if param_dist == 0.0 and node.name not in PARAMETRIC_ROTATIONS:
                            exact_inverse = 1.0  # non-parametric same-gate match

            features.append({
                "exact_inverse": exact_inverse,
                "same_qubits": same_qubits,
                "same_gate_type": same_gate_type,
                "param_inverse_distance": param_dist,
            })
        return features

    def _get_obs(self):
        obs_l, self.valid_left = self.board_left.get_observation(
            self.board_width, self.max_gate_arity, self.board_n_cols
        )
        obs_r, self.valid_right = self.board_right.get_observation(
            self.board_width, self.max_gate_arity, self.board_n_cols
        )

        max_peek = min(self.max_peek_gates, self.board_width)
        left_peeks = self._peek_dd_metrics(self.valid_left[:max_peek], self.board_left, is_left=True)
        right_peeks = self._peek_dd_metrics(self.valid_right[:max_peek], self.board_right, is_left=False)

        left_match = self._match_features(
            self.valid_left[:max_peek], self.board_left,
            self.valid_right[:max_peek], self.board_right,
        )
        right_match = self._match_features(
            self.valid_right[:max_peek], self.board_right,
            self.valid_left[:max_peek], self.board_left,
        )

        for k, p in enumerate(left_peeks):
            obs_l[k, 7] = p["delta_log_growth"]
            obs_l[k, 8] = p["delta_peak_if_taken"]
            obs_l[k, 9] = p["delta_trace"]
            obs_l[k, 10] = left_match[k]["exact_inverse"]
            obs_l[k, 11] = left_match[k]["same_qubits"]
            obs_l[k, 12] = left_match[k]["same_gate_type"]
            obs_l[k, 13] = left_match[k]["param_inverse_distance"]

        for k, p in enumerate(right_peeks):
            obs_r[k, 7] = p["delta_log_growth"]
            obs_r[k, 8] = p["delta_peak_if_taken"]
            obs_r[k, 9] = p["delta_trace"]
            obs_r[k, 10] = right_match[k]["exact_inverse"]
            obs_r[k, 11] = right_match[k]["same_qubits"]
            obs_r[k, 12] = right_match[k]["same_gate_type"]
            obs_r[k, 13] = right_match[k]["param_inverse_distance"]

        if self.disabled_cols:
            cols = list(self.disabled_cols)
            obs_l[:, cols] = 0.0
            obs_r[:, cols] = 0.0

        boards = np.stack([obs_l, obs_r])

        current_log_size = float(np.log1p(self.keeper.node_count))
        peak_log = float(np.log1p(self.max_nodes_peak))
        left_remaining = len(self.board_left.dag.op_nodes())
        right_remaining = len(self.board_right.dag.op_nodes())

        left_signatures = set()
        right_signatures = set()
        for node in self.valid_left:
            qt = tuple(self.board_left.qubit_to_index[q] for q in node.qargs)
            left_signatures.add((node.name, qt))
        for node in self.valid_right:
            qt = tuple(self.board_right.qubit_to_index[q] for q in node.qargs)
            right_signatures.add((node.name, qt))

        inverse_matches = 0
        for node in self.valid_left:
            inv_name = INVERSE_MAP.get(node.name)
            if inv_name is not None:
                qt = tuple(self.board_left.qubit_to_index[q] for q in node.qargs)
                if (inv_name, qt) in right_signatures:
                    inverse_matches += 1

        union_size = len(left_signatures | right_signatures)
        if union_size > 0:
            right_inv_signatures = {(INVERSE_MAP.get(name, name), qt) for name, qt in right_signatures}
            overlap_score = len(left_signatures & right_inv_signatures) / union_size
        else:
            overlap_score = 0.0

        all_peeks = left_peeks + right_peeks
        if all_peeks:
            best_delta_peak = min(float(p["delta_peak_if_taken"]) for p in all_peeks)
            best_delta_trace = max(float(p["delta_trace"]) for p in all_peeks)
        else:
            best_delta_peak = 0.0
            best_delta_trace = 0.0

        global_feat = np.array([
            current_log_size,                                            # 0
            peak_log,                                                    # 1
            current_log_size - self.prev_log_nodes,                      # 2
            float(self.keeper.current_trace_score),                      # 3
            float(self.keeper.current_trace_score - self.prev_trace_score),  # 4
            left_remaining / self.initial_total_gates,                   # 5
            right_remaining / self.initial_total_gates,                  # 6
            self.steps / max(1, self.max_steps),                         # 7
            self.prev_side,                                              # 8
            inverse_matches / max(1, self.board_width),                  # 9
            overlap_score,                                               # 10
            best_delta_peak,                                             # 11
            best_delta_trace,                                            # 12
        ], dtype=np.float32)
        if self.disabled_globals:
            global_feat[list(self.disabled_globals)] = 0.0

        return {"boards": boards, "global": global_feat}

    def action_masks(self):
        mask = [False] * (2 * self.board_width)
        for i in range(len(self.valid_left)):
            mask[i] = True
        for i in range(len(self.valid_right)):
            mask[self.board_width + i] = True
        return mask

    def _auto_fast_forward(self):
        """
        Auto-apply exact matching gates on both frontiers.
        Kept optional. In training this should remain disabled if you want the
        agent to learn the cancellations itself.
        """
        while True:
            _, valid_left = self.board_left.get_observation(
                self.board_width, self.max_gate_arity, self.board_n_cols
            )
            _, valid_right = self.board_right.get_observation(
                self.board_width, self.max_gate_arity, self.board_n_cols
            )
            if not valid_left or not valid_right:
                break

            match_found = False
            for l_node in valid_left:
                l_qt = tuple(self.board_left.qubit_to_index[q] for q in l_node.qargs)
                for r_node in valid_right:
                    r_qt = tuple(self.board_right.qubit_to_index[q] for q in r_node.qargs)
                    if (
                        l_node.name == r_node.name
                        and l_qt == r_qt
                        and tuple(l_node.op.params) == tuple(r_node.op.params)
                    ):
                        self.keeper.apply_gate_left(l_node.op, list(l_qt))
                        self.board_left.dag.remove_op_node(l_node)
                        self.keeper.apply_gate_right_inverse(r_node.op, list(r_qt))
                        self.board_right.dag.remove_op_node(r_node)
                        match_found = True
                        break
                if match_found:
                    break
            if not match_found:
                break

    def close(self):
        self.board_left = None
        self.board_right = None
        self.keeper = None

    def render_dd(self, filename="final_dd"):
        print(f"Exporting DD to {filename}...")
        try:
            graphviz.Source(
                self.keeper.current_dd.to_dot(edge_labels=True)
            ).render(filename, format="png", cleanup=True)
        except Exception as e:
            print(f"Failed to render DD: {e}")
