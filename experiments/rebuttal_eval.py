"""
experiments/rebuttal_eval.py
============================
Evaluation harness for the AAAI-27 paper (experiment ids E1-E13 name the result files in results/rebuttal/).

Every (pair, method, preprocessing) run happens in its own forked process with the same
limits: wall clock (--timeout, default 60 s), DD node cap 2e4, and a step cap that is
never below the number of gates (max(3000, m + m' + 10), 3000 = the paper's RL setting).
Each run writes one JSONL row: outcome class, correctness against the reference verdict,
retained and peek DD peaks, peak RSS, time split (preprocessing / policy / env / DD apply /
peeks), DD multiplication counts and raw frontier sizes before the W-truncation.
Rows are keyed by (suite, pair_id, method, prep); rerunning resumes.

Methods
  rl_s1525 ... rl_s9999   submitted Peaq models (W=20, K=4)
  qcec_naive / qcec_proportional / qcec_lookahead
                          fixed schemes, ported from run_p1.py. They run with K=0 so the
                          env does not compute observation peeks they never read; the
                          *_obs variants keep K=4 and reproduce the paper's timing setup.
  lin_naive / lin_proportional / lin_proportional_dyn / lin_lookahead
                          the fixed schemes on each circuit's gates in circuit order (MQT linear
                          op streams, identity_keeper_env_updated, as benchmark_qcec_python_updated.py
                          and the submitted random study). The qcec_* schemes above take slot 0 of
                          Peaq's frontier instead, i.e. the executable gate on the lowest qubit.
  greedy_peek             non-learned, same information as Peaq: among the 2K peeked
                          candidates pick min delta_peak, then min delta_log, max delta_trace
  greedy_peek_match       as greedy_peek, but prefers exact counterparts at equal delta_peak
  greedy_peek_k20         greedy_peek with every visible candidate peeked (K=W=20)
  beam_b2 / beam_b4 / beam_b8
                          beam search over the same K=4 candidates per side (frontier_search.py)
  exact_opt               minimum achievable peak over all schedules (small pairs only)
  mqtqcec_*               MQT QCEC: default portfolio, alternating DD checker per scheme
                          (with / without its own preprocessing), ZX only, simulation only
Preprocessing: none | sound (Cluster, sound=True) | original (Cluster as submitted);
  Cluster bounds can be set as sound:k1=3,k2=4,nu=5,mu=3 (nu=n means the pair's qubit count).
Suites: mqtbench (185 pairs), mutants (95), random (the paper's 969 random pairs, regenerated
  from seed 42), extrap (21-30 qubits), transfer (alg circuits recompiled with other
  optimization levels / gate sets). Generated suites are cached in results/rebuttal/pairs/.

  .venv/bin/python experiments/rebuttal_eval.py --suite mqtbench --out results/rebuttal/e1_mqtbench.jsonl
  .venv/bin/python experiments/rebuttal_eval.py --suite mutants --out results/rebuttal/e2_mutants.jsonl
  .venv/bin/python experiments/rebuttal_eval.py --suite mqtbench --families qaoa --methods rl_s1525 --dry-run
"""

import argparse
import json
import multiprocessing as mp
import os
import pickle
import resource
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import Operator  # noqa: E402

from functional_cluster_profiler import preprocess_functional_clusters  # noqa: E402
from identity_keeper_env import IdentityKeeperEnv  # noqa: E402

CIRCUITS_ALG = os.path.join(_REPO, "circuits", "alg")
CIRCUITS_COMP = os.path.join(_REPO, "circuits", "compiled")
RL_MODELS = {
    "rl_s1525": "ppo_identity_keeper_v4_general_1525",
    "rl_s2024": "ppo_identity_keeper_v4_general_s2024",
    "rl_s7777": "ppo_identity_keeper_v4_general_s7777",
    "rl_s314": "ppo_identity_keeper_v4_general_s314",
    "rl_s9999": "ppo_identity_keeper_v4_general_s9999",
}
FIXED = ["qcec_naive", "qcec_proportional", "qcec_lookahead", "qcec_proportional_dyn"]
GREEDY = ["greedy_peek", "greedy_peek_match", "greedy_peek_k20"]
LINEAR = ["lin_naive", "lin_proportional", "lin_proportional_dyn", "lin_lookahead"]
BEAM = {"beam_b2": 2, "beam_b4": 4, "beam_b8": 8}
_ALT_ONLY = dict(run_alternating_checker=True, run_simulation_checker=False, run_zx_checker=False,
                 run_construction_checker=False, parallel=False)
_NO_OPT = dict(fuse_single_qubit_gates=False, reorder_operations=False, reconstruct_swaps=False,
               elide_permutations=False)
QCEC_METHODS = {  # values: (verify kwargs, alternating scheme name or None)
    "mqtqcec_default": ({}, None),
    "mqtqcec_default_nozx": (dict(run_zx_checker=False), None),  # default portfolio, ZX off
    "mqtqcec_alt_proportional": (_ALT_ONLY, "proportional"),
    "mqtqcec_alt_lookahead": (_ALT_ONLY, "lookahead"),
    "mqtqcec_alt_naive": (_ALT_ONLY, "naive"),
    "mqtqcec_alt_proportional_noopt": ({**_ALT_ONLY, **_NO_OPT}, "proportional"),
    "mqtqcec_zx": (dict(run_alternating_checker=False, run_simulation_checker=False, run_zx_checker=True,
                        run_construction_checker=False, parallel=False), None),
    "mqtqcec_sim": (dict(run_alternating_checker=False, run_simulation_checker=True, run_zx_checker=False,
                         run_construction_checker=False, parallel=False), None),
}
DEFAULT_METHODS = list(RL_MODELS) + FIXED + GREEDY
NODE_LIMIT = 20000
EXACT_MAX_STATES = 200_000
TIMEOUT = 60.0  # set from --timeout; read by QCEC runs inside the forked child
IDENTITY_TOLERANCE = None  # set from --identity-tolerance
PAIR_CACHE = os.path.join(_REPO, "results", "rebuttal", "pairs")
TRAINED = {}  # method name -> env settings of a trained run (filled from --models)


def register_model(path):
    """runs/<group>/<id>/model.zip -> method '<id>@final'; model_3000000.zip -> '<id>@3000000'."""
    path = os.path.abspath(path)
    run_dir = os.path.dirname(path)
    with open(os.path.join(run_dir, "logs", "config.json")) as f:
        cfg = json.load(f)
    stem = os.path.basename(path)[:-len(".zip")]
    name = f"{os.path.basename(run_dir)}@{'final' if stem == 'model' else stem.split('_')[-1]}"
    TRAINED[name] = {"path": path, "W": cfg["max_slots"], "K": cfg["max_peek"],
                     "disabled_cols": cfg["disabled_cols"], "disabled_globals": cfg["disabled_globals"],
                     "fix_trace": cfg.get("fix_trace", False)}
    return name
PROGRESS = ["steps", "peak", "nodes", "policy_s", "env_s", "dd_s", "peek_s", "peek_max",
            "max_front_l", "max_front_r", "trunc_steps", "peek_trunc_steps", "peeks", "applies"]


# ── pairs ─────────────────────────────────────────────────────────────────────

@dataclass
class Pair:
    suite: str
    pair_id: str
    family: str
    num_qubits: int
    mutation: str
    reference: str              # "equivalent" | "not_equivalent" | "unknown"
    reference_source: str
    qc1: QuantumCircuit = field(repr=False)
    qc2: QuantumCircuit = field(repr=False)


def _load(family, n):
    alg = os.path.join(CIRCUITS_ALG, f"{family}_{n}q.qasm")
    comp = os.path.join(CIRCUITS_COMP, f"{family}_{n}q.qasm")
    if not (os.path.exists(alg) and os.path.exists(comp)):
        return None, None
    return QuantumCircuit.from_qasm_file(alg), QuantumCircuit.from_qasm_file(comp)


def _p1_mqt_verdicts():
    """MQT QCEC reference verdicts from the submitted P1 run (duplicate rows collapsed)."""
    path = os.path.join(_REPO, "results", "p1_results.csv")
    d = pd.read_csv(path)
    d = d[(d.method == "mqt_qcec") & (d.preprocessing == False)]  # noqa: E712
    verdict = {}
    for (fam, n), g in d.groupby(["family", "n_qubits"]):
        verdict[(fam, int(n))] = "equivalent" if (g.is_equivalent == True).any() else "not_equivalent"  # noqa: E712
    return verdict


REFERENCE_CACHE = os.path.join(_REPO, "results", "rebuttal", "reference_cache.json")


def _qcec_verdict_child(qc1, qc2, timeout, conn):
    import mqt.qcec as qcec
    res = qcec.verify(qc1, qc2, timeout=timeout)
    conn.send(str(res.equivalence).split(".")[-1].lower())
    conn.close()


def _qcec_reference(key, qc1, qc2, timeout=60):
    """MQT QCEC verdict, cached on disk. qcec.verify does not always honour its own
    timeout (it hung > 40 min on qaoa_20q once), so it runs in a child that is killed."""
    cache = {}
    if os.path.exists(REFERENCE_CACHE):
        with open(REFERENCE_CACHE) as f:
            cache = json.load(f)
    if key not in cache:
        ctx = mp.get_context("fork")
        recv, send = ctx.Pipe(duplex=False)
        p = ctx.Process(target=_qcec_verdict_child, args=(qc1, qc2, timeout, send), daemon=True)
        p.start()
        send.close()
        v = recv.recv() if recv.poll(timeout + 10) else "timeout"
        p.kill()
        p.join(1)
        if v in ("equivalent", "equivalent_up_to_global_phase"):
            cache[key] = "equivalent"
        else:
            cache[key] = "not_equivalent" if v == "not_equivalent" else "unknown"
        os.makedirs(os.path.dirname(REFERENCE_CACHE), exist_ok=True)
        tmp = f"{REFERENCE_CACHE}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(cache, f, indent=1, sort_keys=True)
        os.replace(tmp, REFERENCE_CACHE)
    return cache[key]


def mqtbench_pairs(families=None):
    from run_p1 import BENCHMARKS
    ranges = {**BENCHMARKS, "qaoa": range(2, 21)}  # the paper's 2-20 qubits (run_p1 stopped at 19)
    verdicts = _p1_mqt_verdicts()
    for fam, qrange in ranges.items():
        if families and fam not in families:
            continue
        for n in qrange:
            qc1, qc2 = _load(fam, n)
            if qc1 is None:
                continue
            if (fam, n) in verdicts:
                ref, src = verdicts[(fam, n)], "mqt_qcec_p1"
            else:
                ref, src = _qcec_reference(f"{fam}_{n}q", qc1, qc2), "mqt_qcec_rerun"
            yield Pair("mqtbench", f"{fam}_{n}q", fam, n, "none", ref, src, qc1, qc2)


def mutant_pairs(families=None):
    import mutate as M
    angle_cfgs = [(op, cfg) for op, cfg in M.MUTATIONS if op == "angle_offset"]
    other_cfgs = [(op, cfg) for op, cfg in M.MUTATIONS if op != "angle_offset"]
    for fam in M.FAMILIES:
        if families and fam not in families:
            continue
        for n in [s for s in M.DEFAULT_SIZES if s <= M.FAMILY_MAX.get(fam, 20)]:
            qc1, qc2 = _load(fam, n)
            if qc1 is None:
                continue
            cfgs = other_cfgs + (angle_cfgs if fam in ("bv", "qaoa") and n in (6, 12) else [])
            for op, cfg in cfgs:
                label = M.mutation_label(op, cfg)
                try:
                    mut = M.apply_mutation(qc2, op, cfg)
                except ValueError:
                    continue
                gt = M.verify_noneq(qc1, mut)
                ref, src = ("not_equivalent", "exact") if gt == "noneq_verified" else (
                    ("equivalent", "exact") if gt == "equivalent_BUG" else ("not_equivalent", "by_construction"))
                yield Pair("mutants", f"{fam}_{n}q_{label}", fam, n, label, ref, src, qc1, mut)


def _cached(name, builder):
    """Build a generated suite once; pickle keeps rotation angles bit-exact."""
    path = os.path.join(PAIR_CACHE, f"{name}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    pairs = list(builder())
    os.makedirs(PAIR_CACHE, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"  # atomic: concurrent cluster tasks may build it too
    with open(tmp, "wb") as f:
        pickle.dump(pairs, f)
    os.replace(tmp, path)
    return pairs


def random_pairs(families=None):
    """The paper's random study: run_random_entanglement.py with 1000 circuits, 4-30 qubits,
    seed 42. Only the 969 pairs its MQT QCEC sanity check confirmed were evaluated there."""
    def build():
        import run_random_entanglement as RE
        px = pd.read_csv(os.path.join(_REPO, "results", "px_random_entanglement.csv"))
        kept = px[px.mqt_verified == True].drop_duplicates("circuit_id").set_index("circuit_id")  # noqa: E712
        rng = np.random.default_rng(42)
        for idx in range(1000):
            n = int(rng.integers(4, 31))
            seed_tp = int(rng.integers(0, 2**31))
            ent = "low" if idx % 2 == 0 else "mid"
            qa, qc, m = RE.make_circuit_pair(n, rng, seed_tp, entanglement=ent)
            if idx not in kept.index:
                continue
            if (m["n_gates_alg"], m["n_gates_comp"]) != (kept.at[idx, "n_gates_alg"], kept.at[idx, "n_gates_comp"]):
                raise RuntimeError(
                    f"random pair {idx} does not reproduce the submitted run: transpile() at "
                    f"optimization level 3 depends on the platform's floating point (it reproduces on "
                    f"the macOS laptop, not on Linux). Use the laptop-built {PAIR_CACHE}/random.pkl.")
            yield Pair("random", f"random_{idx}", f"random_{ent}", n, "none", "equivalent", "mqt_qcec_px", qa, qc)
    return [p for p in _cached("random", build) if not families or p.family in families]


def extrap_pairs(families=None):
    """21-30 qubits, beyond the 20-qubit training range (run_p7.py families)."""
    from run_p7 import BENCHMARKS as P7
    for fam, qrange in P7.items():
        if families and fam not in families:
            continue
        for n in qrange:
            qc1, qc2 = _load(fam, n)
            if qc1 is None:
                continue
            ref = _qcec_reference(f"{fam}_{n}q", qc1, qc2)
            yield Pair("extrap", f"{fam}_{n}q", fam, n, "none", ref, "mqt_qcec_rerun", qc1, qc2)


# Distribution shift: the same algorithm circuits, compiled differently from the paper's
# MQT Bench files ({rz, sx, x, cx}, Qiskit optimization level 3).
TRANSFER_CONFIGS = {
    "opt0": (["rz", "sx", "x", "cx"], 0),
    "opt1": (["rz", "sx", "x", "cx"], 1),
    "opt2": (["rz", "sx", "x", "cx"], 2),
    "opt3": (["rz", "sx", "x", "cx"], 3),
    "cz": (["rz", "sx", "x", "cz"], 3),
    "rxrzcz": (["rx", "rz", "cz"], 3),
    "rzz": (["rzz", "rz", "ry", "rx"], 3),
}
TRANSFER_SIZES = [4, 8, 12, 16, 20]


def _compile_equivalent(qa, basis, level, seed=1):
    """transpile() may elide a final permutation into qc.layout, which a plain unitary does not
    see (this is what makes the MQT Bench QFT-Entangled / GraphState files non-equivalent).
    Append that permutation in the target basis so the pair is equivalent as unitaries."""
    from qiskit import transpile
    from qiskit.circuit.library import PermutationGate
    qc = transpile(qa, basis_gates=basis, optimization_level=level, seed_transpiler=seed)
    perm = qc.layout.routing_permutation() if qc.layout is not None else None
    if perm and perm != list(range(qc.num_qubits)):
        fix = QuantumCircuit(qc.num_qubits)
        fix.append(PermutationGate(perm), range(qc.num_qubits))
        qc = qc.compose(transpile(fix, basis_gates=basis, optimization_level=0))
    out = QuantumCircuit(qc.num_qubits)
    for inst in qc.data:  # drop the layout and any register bookkeeping
        out.append(inst.operation, [qc.find_bit(q).index for q in inst.qubits])
    return out


def transfer_pairs(families=None):
    def build():
        import mutate as M
        for fam in M.FAMILIES:
            for n in [s for s in TRANSFER_SIZES if s <= (16 if fam == "qftentangled" else 20)]:
                path = os.path.join(CIRCUITS_ALG, f"{fam}_{n}q.qasm")
                if not os.path.exists(path):
                    continue
                qa = QuantumCircuit.from_qasm_file(path)
                for cfg, (basis, level) in TRANSFER_CONFIGS.items():
                    qc = _compile_equivalent(qa, basis, level)
                    if n <= 10:
                        ok = Operator(qa).equiv(Operator(qc))
                        ref, src = ("equivalent" if ok else "not_equivalent"), "exact"
                    else:
                        ref, src = "equivalent", "by_construction"
                    yield Pair("transfer", f"{fam}_{n}q_{cfg}", fam, n, cfg, ref, src, qa, qc)
    return [p for p in _cached("transfer", build) if not families or p.family in families]


# Device-style targets (native gate set + connectivity), compiled by Qiskit at optimization
# level 3 on an n-qubit coupling map, as MQT Bench's "mapped" level does for real devices.
ARCH_CONFIGS = {
    "ibm_falcon_cx_heavyhex": (["rz", "sx", "x", "cx"], "heavyhex"),
    "ibm_eagle_ecr_heavyhex": (["rz", "sx", "x", "ecr"], "heavyhex"),
    "ibm_heron_cz_heavyhex": (["rz", "sx", "x", "cz"], "heavyhex"),
    "oqc_ecr_ring": (["rz", "sx", "x", "ecr"], "ring"),
    "rigetti_cz_grid": (["rx", "rz", "cz"], "grid"),
    "ionq_rxx_all": (["rxx", "rz", "ry", "rx"], None),
    "cx_line": (["rz", "sx", "x", "cx"], "line"),
}


def _coupling(topology, n):
    from qiskit.transpiler import CouplingMap
    if topology is None:
        return None
    if topology == "line":
        return CouplingMap.from_line(n)
    if topology == "ring":
        return CouplingMap.from_ring(n)
    if topology == "grid":
        rows = max(r for r in range(1, int(n ** 0.5) + 1) if n % r == 0)
        return CouplingMap.from_grid(rows, n // rows)
    if topology == "heavyhex":  # connected n-qubit piece of IBM's heavy-hex lattice
        d = 3
        while (5 * d * d - 2 * d - 1) // 2 < n:
            d += 2
        full = CouplingMap.from_heavy_hex(d)
        order, seen = [], {0}
        frontier = [0]
        while frontier and len(order) < n:
            q = frontier.pop(0)
            order.append(q)
            for nb in sorted(full.neighbors(q)):
                if nb not in seen:
                    seen.add(nb)
                    frontier.append(nb)
        return full.reduce(order[:n])
    raise ValueError(topology)


def _compile_mapped(qa, basis, coupling, level=3, seed=1):
    """Compile onto `coupling`, then express the result on the algorithm's qubit labels:
    relabel wires by the initial layout and append the permutation that brings every
    qubit back from its final (routed) position, so the pair is equivalent as unitaries."""
    from qiskit import transpile
    from qiskit.circuit.library import PermutationGate
    n = qa.num_qubits
    qc = transpile(qa, basis_gates=basis, optimization_level=level, seed_transpiler=seed,
                   coupling_map=coupling)
    if qc.layout is None:
        init = final = list(range(n))
    else:
        init = qc.layout.initial_index_layout(filter_ancillas=True)
        final = qc.layout.final_index_layout(filter_ancillas=True)
    inv_init = {p: v for v, p in enumerate(init)}
    out = QuantumCircuit(n)
    for inst in qc.data:
        out.append(inst.operation, [inv_init[qc.find_bit(q).index] for q in inst.qubits])
    where = [inv_init[final[v]] for v in range(n)]
    if where != list(range(n)):
        fix = QuantumCircuit(n)
        fix.append(PermutationGate(where), range(n))
        out = out.compose(transpile(fix, basis_gates=basis, optimization_level=0))
    return out


def arch_pairs(families=None):
    def build():
        import mutate as M
        for fam in M.FAMILIES:
            for n in [s for s in TRANSFER_SIZES if s <= (16 if fam == "qftentangled" else 20)]:
                path = os.path.join(CIRCUITS_ALG, f"{fam}_{n}q.qasm")
                if not os.path.exists(path):
                    continue
                qa = QuantumCircuit.from_qasm_file(path)
                for cfg, (basis, topology) in ARCH_CONFIGS.items():
                    qc = _compile_mapped(qa, basis, _coupling(topology, n))
                    if n <= 10:
                        ok = Operator(qa).equiv(Operator(qc))
                        ref, src = ("equivalent" if ok else "not_equivalent"), "exact"
                    else:
                        ref, src = "equivalent", "by_construction"
                    yield Pair("arch", f"{fam}_{n}q_{cfg}", fam, n, cfg, ref, src, qa, qc)
    return [p for p in _cached("arch", build) if not families or p.family in families]


TKET_DIR = os.path.join(PAIR_CACHE, "tket")


def tket_pairs(families=None):
    """Second compiler: the same algorithm circuits compiled by TKET to {rz, sx, x, cx}
    (experiments/compile_tket.py writes results/rebuttal/pairs/tket/<strategy>/<pair>.qasm)."""
    def build():
        for strategy in sorted(os.listdir(TKET_DIR)):
            for path in sorted(os.listdir(os.path.join(TKET_DIR, strategy))):
                name = path[:-len(".qasm")]
                fam, nq = name.rsplit("_", 1)
                n = int(nq[:-1])
                qa = QuantumCircuit.from_qasm_file(os.path.join(CIRCUITS_ALG, f"{name}.qasm"))
                qc = QuantumCircuit.from_qasm_file(os.path.join(TKET_DIR, strategy, path))
                if n <= 10:
                    ok = Operator(qa).equiv(Operator(qc))
                    ref, src = ("equivalent" if ok else "not_equivalent"), "exact"
                else:
                    ref, src = "equivalent", "by_construction"
                yield Pair("tket", f"{name}_{strategy}", fam, n, strategy, ref, src, qa, qc)
    return [p for p in _cached("tket", build) if not families or p.family in families]


SCALE_FAMILIES = ["qaoa", "vqe_su2", "vqe_real_amp", "qnn", "dj", "ghz", "wstate", "bv", "graphstate"]
SCALE_SIZES = [32, 40, 48, 64]
_UNROLL_BASIS = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "p", "u",
                 "cx", "cz", "cp", "rzz", "swap"]


def scale_pairs(families=None):
    """Widths beyond the paper (32-64 qubits): MQT Bench algorithm-level circuits generated
    with mqt.bench (composite gates such as the DJ oracle unrolled to standard gates at
    optimization level 0), compiled like the paper's files (Qiskit O3, {rz, sx, x, cx})."""
    def build():
        from qiskit import transpile
        from mqt.bench import BenchmarkLevel, get_benchmark
        for fam in SCALE_FAMILIES:
            for n in SCALE_SIZES:
                raw = get_benchmark(fam, BenchmarkLevel.ALG, n).remove_final_measurements(inplace=False)
                raw = transpile(raw, basis_gates=_UNROLL_BASIS, optimization_level=0)
                qa = QuantumCircuit(n)
                for inst in raw.data:
                    if inst.operation.name not in ("measure", "barrier"):
                        qa.append(inst.operation, [raw.find_bit(q).index for q in inst.qubits])
                qc = _compile_equivalent(qa, ["rz", "sx", "x", "cx"], 3)
                yield Pair("scale", f"{fam}_{n}q", fam, n, "none", "equivalent", "by_construction", qa, qc)
    return [p for p in _cached("scale", build) if not families or p.family in families]


SUITES = {"mqtbench": mqtbench_pairs, "mutants": mutant_pairs, "random": random_pairs,
          "extrap": extrap_pairs, "transfer": transfer_pairs, "arch": arch_pairs,
          "tket": tket_pairs, "scale": scale_pairs}


def prep_kwargs(prep, num_qubits):
    """'sound' | 'original' | 'sound:k1=3,k2=4,nu=5,mu=3' (nu=n: the pair's qubit count)."""
    name, _, params = prep.partition(":")
    if name not in ("sound", "original"):
        raise ValueError(f"unknown preprocessing {prep!r}")
    names = {"k1": "max_group1", "k2": "max_group2", "nu": "max_multi_support_span",
             "mu": "max_multi_support_qubits"}
    kwargs = {"sound": name == "sound"}
    for item in filter(None, params.split(",")):
        key, value = item.split("=")
        kwargs[names[key]] = num_qubits if value == "n" else int(value)
    return kwargs


# ── methods ───────────────────────────────────────────────────────────────────

def method_config(method):
    """Env settings per method: (max_action_slots W, max_peek_gates K)."""
    if method in TRAINED:
        return TRAINED[method]["W"], TRAINED[method]["K"]
    if method in RL_MODELS or method in ("greedy_peek", "greedy_peek_match") or method.endswith("_obs"):
        return 20, 4
    if method == "greedy_peek_k20":
        return 20, 20
    if method in FIXED:
        return 20, 0
    if method in BEAM:
        return None, 4
    if method == "exact_opt" or method in QCEC_METHODS or method in LINEAR:
        return None, None
    raise ValueError(f"unknown method {method}")


class FixedScheme:
    """naive / proportional / lookahead, as in experiments/run_p1.py::run_classical, plus
    qcec_proportional_dyn: MQT QCEC's ProportionalApplicationScheme ported exactly (each
    round applies `ratio` gates of the circuit with more gates *remaining* and one of the
    other, the ratio recomputed every round; QCEC's own preprocessing is not applied).
    The manuscript's qcec_proportional fixes the ratio once from the total gate counts."""

    def __init__(self, scheme, env, stats):
        self.scheme = scheme.replace("_obs", "")
        self.env = env
        self.stats = stats
        self.size1 = len(env.board_left.dag.op_nodes())
        self.size2 = len(env.board_right.dag.op_nodes())
        self.ratio = 1
        if self.size1 > 0 and self.size2 > 0:
            mini, maxi = min(self.size1, self.size2), max(self.size1, self.size2)
            self.ratio = max((maxi + (mini // 2)) // mini, 1)
        self.left_remaining, self.right_remaining = self.size1, self.size2
        self.pending = []

    def __call__(self, obs, steps):
        action = self._choose(steps)
        if action < self.env.board_width:
            self.left_remaining -= 1
        else:
            self.right_remaining -= 1
        return action

    def _choose(self, steps):
        env, W = self.env, self.env.board_width
        masks = env.action_masks()
        vl, vr = sum(masks[:W]), sum(masks[W:])
        if self.scheme == "qcec_proportional_dyn":
            if vl == 0 or vr == 0:  # one circuit finished: apply the rest of the other
                return 0 if vl else W
            if not self.pending:
                r1, r2 = self.left_remaining, self.right_remaining
                lo, hi = min(r1, r2), max(r1, r2)
                ratio = max((hi + lo // 2) // lo, 1)
                self.pending = [0] * ratio + [W] if r1 >= r2 else [0] + [W] * ratio
            return self.pending.pop(0)
        if self.scheme == "qcec_naive":
            if steps % 2 == 0 and vl > 0:
                return 0
            if vr > 0:
                return W
            return 0
        if self.scheme == "qcec_proportional":
            cycle = self.ratio + 1
            if vl > 0 and vr > 0:
                if self.size1 >= self.size2:
                    return 0 if steps % cycle < self.ratio else W
                return W if steps % cycle < self.ratio else 0
            return 0 if vl > 0 else W
        # lookahead: tentatively apply both frontier heads, keep the smaller DD
        if vl == 0:
            return W
        if vr == 0:
            return 0
        keeper, pkg = env.keeper, env.keeper.dd_package
        g_l, g_r = env.valid_left[0], env.valid_right[0]
        op_l = keeper._get_gate_dd(g_l.op, [env.board_left.qubit_to_index[q] for q in g_l.qargs])
        dd_l = pkg.matrix_multiply(op_l, keeper.current_dd)
        pkg.inc_ref_mat(dd_l)
        sz_l = dd_l.size() if callable(dd_l.size) else dd_l.size
        op_r = keeper._get_gate_dd(g_r.op, [env.board_right.qubit_to_index[q] for q in g_r.qargs])
        op_inv = pkg.conjugate_transpose(op_r)
        pkg.inc_ref_mat(op_inv)
        dd_r = pkg.matrix_multiply(keeper.current_dd, op_inv)
        pkg.inc_ref_mat(dd_r)
        sz_r = dd_r.size() if callable(dd_r.size) else dd_r.size
        pkg.dec_ref_mat(dd_l)
        pkg.dec_ref_mat(dd_r)
        pkg.dec_ref_mat(op_inv)
        if len(g_l.op.params) > 0:
            pkg.dec_ref_mat(op_l)
        if len(g_r.op.params) > 0:
            pkg.dec_ref_mat(op_r)
        self.stats["peeks"] += 2
        self.stats["peek_max"] = max(self.stats["peek_max"], sz_l, sz_r)
        return 0 if sz_l <= sz_r else W


class GreedyPeek:
    """Non-learned scheduler over the same peeked candidates the policy sees."""

    def __init__(self, env, prefer_match):
        self.env = env
        self.prefer_match = prefer_match

    def __call__(self, obs, steps):
        env, W = self.env, self.env.board_width
        K = min(env.max_peek_gates, W)
        boards = obs["boards"]
        best = None
        for side, valid in ((0, env.valid_left), (1, env.valid_right)):
            for k in range(min(K, len(valid))):
                row = boards[side, k]
                if self.prefer_match:
                    key = (row[8], -row[10], row[7], -row[9], side, k)
                else:
                    key = (row[8], row[7], -row[9], side, k)
                if best is None or key < best:
                    best = key
        if best is None:
            return 0 if env.valid_left else W
        return best[-2] * W + best[-1]


class RLPolicy:
    def __init__(self, model, env):
        self.model = model
        self.env = env

    def __call__(self, obs, steps):
        action, _ = self.model.predict(obs, action_masks=self.env.action_masks(), deterministic=True)
        return int(action)


# ── one run (inside the forked child) ─────────────────────────────────────────

def _rss_mb():
    return psutil.Process().memory_info().rss / 2**20


def _instrument(env, stats):
    keeper = env.keeper
    peek_fn, left_fn, right_fn = keeper.peek_gate_metrics, keeper.apply_gate_left, keeper.apply_gate_right_inverse

    def peek(gate, qubits, is_left):
        t = time.perf_counter()
        out = peek_fn(gate, qubits, is_left)
        stats["peek_s"] += time.perf_counter() - t
        stats["peeks"] += 1
        stats["peek_max"] = max(stats["peek_max"], out["nodes_after"])
        return out

    def timed(fn):
        def wrapper(gate, qubits):
            t = time.perf_counter()
            fn(gate, qubits)
            stats["dd_s"] += time.perf_counter() - t
            stats["applies"] += 1
        return wrapper

    keeper.peek_gate_metrics = peek
    keeper.apply_gate_left = timed(left_fn)
    keeper.apply_gate_right_inverse = timed(right_fn)


def run_one(pair, method, prep, models, shared):
    stats = {k: 0.0 for k in PROGRESS}
    t0 = time.perf_counter()
    qc1, qc2 = pair.qc1, pair.qc2
    gates_orig = qc1.size() + qc2.size()
    row = {"num_gates_original": gates_orig, "rss_start_mb": round(_rss_mb(), 1)}

    if prep != "none":
        tp = time.perf_counter()
        r = preprocess_functional_clusters(qc1, qc2, **prep_kwargs(prep, pair.num_qubits))
        row["time_prep_s"] = time.perf_counter() - tp
        row["fully_verified_by_prep"] = bool(r["fully_verified"])
        qc1, qc2 = r["reduced_qc1"], r["reduced_qc2"]
        if r["fully_verified"]:
            row.update(env_result="cluster_certified", result_status="EQ", dd_built=False,
                       peak_retained_dd_nodes=0, num_gates_reduced=0,
                       time_total_s=time.perf_counter() - t0)
            return row
    row["num_gates_reduced"] = qc1.size() + qc2.size()
    if method in BEAM or method == "exact_opt":
        return _run_search(method, qc1, qc2, row, shared, t0)
    if method in QCEC_METHODS:
        return _run_qcec(method, qc1, qc2, row, t0)
    if method in LINEAR:
        return _run_linear(method, qc1, qc2, row, shared, stats, t0)

    W, K = method_config(method)
    trained = TRAINED.get(method, {})
    env = IdentityKeeperEnv(qc1, qc2, max_action_slots=W, max_peek_gates=K, dd_limit=NODE_LIMIT,
                            max_steps=max(3000, qc1.size() + qc2.size() + 10),
                            disabled_cols=trained.get("disabled_cols", ()),
                            disabled_globals=trained.get("disabled_globals", ()),
                            fix_trace=trained.get("fix_trace", False),
                            identity_tolerance=IDENTITY_TOLERANCE)
    _instrument(env, stats)
    te = time.perf_counter()
    obs, _ = env.reset()
    stats["env_s"] += time.perf_counter() - te

    if method in RL_MODELS or method in TRAINED:
        policy = RLPolicy(models[method], env)
    elif method.startswith("qcec_"):
        policy = FixedScheme(method, env, stats)
    else:
        policy = GreedyPeek(env, prefer_match=(method == "greedy_peek_match"))

    steps, done, info = 0, False, {}
    while not done:
        front_l = sum(1 for n in env.board_left.dag.front_layer() if n.name not in ("barrier", "measure"))
        front_r = sum(1 for n in env.board_right.dag.front_layer() if n.name not in ("barrier", "measure"))
        stats["max_front_l"] = max(stats["max_front_l"], front_l)
        stats["max_front_r"] = max(stats["max_front_r"], front_r)
        stats["trunc_steps"] += (front_l > W or front_r > W)
        stats["peek_trunc_steps"] += (front_l > K or front_r > K)

        tp = time.perf_counter()
        action = policy(obs, steps)
        stats["policy_s"] += time.perf_counter() - tp
        te = time.perf_counter()
        obs, _, terminated, truncated, info = env.step(action)
        stats["env_s"] += time.perf_counter() - te
        done = terminated or truncated
        steps += 1
        stats["steps"] = steps
        stats["peak"] = env.max_nodes_peak
        stats["nodes"] = env.keeper.node_count
        for k, name in enumerate(PROGRESS):
            shared[k] = float(stats[name])

    status = {"solved": "EQ", "failed": "NEQ", "exploded": "INCONCLUSIVE_NODES",
              "timeout": "INCONCLUSIVE_STEPS"}.get(info.get("result"), "ERROR")
    row.update(env_result=info.get("result"), result_status=status, dd_built=True,
               peak_retained_dd_nodes=int(info.get("max_nodes_peak", env.max_nodes_peak)),
               time_total_s=time.perf_counter() - t0)
    row.update(_stats_fields(stats))
    _identity_audit(row, env.keeper)
    row["peak_rss_child_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                     / (2**20 if sys.platform == "darwin" else 2**10), 1)
    return row


def _identity_audit(row, keeper):
    """With --identity-tolerance, record for an EQ verdict whether the strict identity test
    (mqt.core is_identity up to global phase) also accepts the final DD, and 1 - |Tr(D)|/2^n.
    Computed after time_total_s, so timings are unaffected."""
    if IDENTITY_TOLERANCE is None or row.get("result_status") != "EQ":
        return
    from basic_checker import IdentityKeeper as _K
    dd = keeper.current_dd
    check = dd.is_identity
    row["identity_strict"] = bool(check(up_to_global_phase=True) if callable(check) else check)
    tr = _K._to_python_complex(keeper.dd_package.trace(dd, keeper.num_qubits))
    row["identity_gap"] = 1.0 - abs(tr)


def _run_search(method, qc1, qc2, row, shared, t0):
    from frontier_search import beam_search, exact_min_peak

    def progress(step, peak, size):
        shared[0], shared[1], shared[2] = step, peak or 0, size or 0

    info = {}
    if method == "exact_opt":
        result, peak = exact_min_peak(qc1, qc2, max_states=EXACT_MAX_STATES, stats=info,
                                      identity_tolerance=IDENTITY_TOLERANCE)
    else:
        result, peak = beam_search(qc1, qc2, BEAM[method], k=4, node_limit=NODE_LIMIT,
                                   stats=info, progress=progress, identity_tolerance=IDENTITY_TOLERANCE)
    status = {"solved": "EQ", "failed": "NEQ", "exploded": "INCONCLUSIVE_NODES",
              "state_limit": "INCONCLUSIVE_STATES"}[result]
    row.update(env_result=result, result_status=status, dd_built=True,
               peak_retained_dd_nodes=int(peak), peak_peek_dd_nodes=int(info.get("peak_peek", 0)),
               dd_multiplications=int(info.get("multiplications", 0)), search_states=info.get("states"),
               steps=info.get("steps"), time_total_s=time.perf_counter() - t0)
    return row


def _run_linear(method, qc1, qc2, row, shared, stats, t0):
    """Fixed schemes on the circuits' gates in circuit order (see LINEAR in the docstring).
    Choices as in benchmark_qcec_python_updated.select_baseline_action; lin_proportional_dyn
    is MQT QCEC's proportional scheme on the same streams (ratio recomputed every round from
    the remaining gates, as FixedScheme does for qcec_proportional_dyn)."""
    from identity_keeper_env_updated import IdentityKeeperEnv as LinearEnv
    env = LinearEnv(qc1, qc2, sequence_window=4, max_steps=max(3000, qc1.size() + qc2.size() + 10),
                    dd_limit=NODE_LIMIT, reorder_mqt=False, auto_cancel_identity_matches=False)
    keeper = env.keeper
    if IDENTITY_TOLERANCE is not None:  # same criterion as basic_checker.IdentityKeeper
        strict = keeper.check_equivalence

        def tolerant():
            ok, fid = strict()
            if ok:
                return ok, fid
            from basic_checker import IdentityKeeper as _K
            fid = abs(_K._to_python_complex(keeper.dd_package.trace(keeper.current_dd, keeper.num_qubits)))
            return 1.0 - fid <= IDENTITY_TOLERANCE, fid
        keeper.check_equivalence = tolerant
    te = time.perf_counter()
    env.reset()
    stats["env_s"] += time.perf_counter() - te
    left, right = env.initial_left_count, env.initial_right_count
    lo, hi = min(left, right), max(left, right)
    static_ratio = max((hi + lo // 2) // lo, 1) if lo else 1
    pending = []

    def choose(steps):
        vl, vr = not env.board_left.is_empty(), not env.board_right.is_empty()
        if not vr:
            return 0
        if not vl:
            return 1
        if method == "lin_naive":
            return 0 if steps % 2 == 0 else 1
        if method == "lin_proportional":
            majority = steps % (static_ratio + 1) < static_ratio
            return int(not majority) if left >= right else int(majority)
        if method == "lin_proportional_dyn":
            if not pending:
                r1, r2 = env.board_left.remaining(), env.board_right.remaining()
                ratio = max((max(r1, r2) + min(r1, r2) // 2) // min(r1, r2), 1)
                pending.extend([0] * ratio + [1] if r1 >= r2 else [0] + [1] * ratio)
            return pending.pop(0)
        sl = keeper.peek_left_size(env.board_left.current())
        sr = keeper.peek_right_size(env.board_right.current())
        stats["peeks"] += 2
        stats["peek_max"] = max(stats["peek_max"], sl, sr)
        return 0 if sl <= sr else 1

    steps, done, info = 0, False, {}
    while not done:
        tp = time.perf_counter()
        action = choose(steps)
        stats["policy_s"] += time.perf_counter() - tp
        te = time.perf_counter()
        _, _, terminated, truncated, info = env.step(action)
        stats["env_s"] += time.perf_counter() - te
        done = terminated or truncated
        steps += 1
        stats["steps"], stats["applies"] = steps, steps
        stats["peak"], stats["nodes"] = env.max_nodes_peak, keeper.node_count
        for k, name in enumerate(PROGRESS):
            shared[k] = float(stats[name])
    status = {"solved": "EQ", "failed": "NEQ", "exploded": "INCONCLUSIVE_NODES",
              "timeout": "INCONCLUSIVE_STEPS"}.get(info.get("result"), "ERROR")
    row.update(env_result=info.get("result"), result_status=status, dd_built=True,
               peak_retained_dd_nodes=int(info.get("max_nodes_peak", env.max_nodes_peak)),
               time_total_s=time.perf_counter() - t0)
    row.update(_stats_fields(stats))
    _identity_audit(row, keeper)
    return row


def _run_qcec(method, qc1, qc2, row, t0):
    import mqt.qcec as qcec
    from mqt.qcec.pyqcec import ApplicationScheme

    kwargs, scheme = QCEC_METHODS[method]
    kwargs = dict(kwargs)
    if scheme:
        kwargs["alternating_scheme"] = getattr(ApplicationScheme, scheme)
    # Its own timeout is not always honoured; the parent kills the process at TIMEOUT anyway.
    res = qcec.verify(qc1, qc2, timeout=max(1.0, TIMEOUT - 5), **kwargs)
    verdict = str(res.equivalence).split(".")[-1].lower()
    status = {"equivalent": "EQ", "equivalent_up_to_global_phase": "EQ", "equivalent_up_to_phase": "EQ",
              "not_equivalent": "NEQ", "probably_equivalent": "PROBABLY_EQ",
              "probably_not_equivalent": "PROBABLY_NEQ"}.get(verdict, "INCONCLUSIVE")
    checkers = res.json().get("checkers", [])
    row.update(env_result=verdict, result_status=status, dd_built=None, peak_retained_dd_nodes=None,
               time_qcec_preprocessing_s=res.preprocessing_time, time_qcec_check_s=res.check_time,
               qcec_checkers=";".join(f"{c.get('checker')}={c.get('equivalence')}" for c in checkers),
               qcec_simulations=res.performed_simulations, time_total_s=time.perf_counter() - t0)
    return row


def _stats_fields(stats):
    return {
        "steps": int(stats["steps"]),
        "peak_peek_dd_nodes": int(stats["peek_max"]) if stats["peeks"] else None,
        "time_policy_s": stats["policy_s"], "time_env_s": stats["env_s"],
        "time_dd_apply_s": stats["dd_s"], "time_peek_s": stats["peek_s"],
        "dd_applies": int(stats["applies"]), "dd_peeks": int(stats["peeks"]),
        "max_frontier_left": int(stats["max_front_l"]), "max_frontier_right": int(stats["max_front_r"]),
        "truncation_steps": int(stats["trunc_steps"]), "peek_truncation_steps": int(stats["peek_trunc_steps"]),
    }


def _child(pair, method, prep, models, shared, conn):
    try:
        conn.send(run_one(pair, method, prep, models, shared))
    except Exception as e:  # report, never crash the sweep
        conn.send({"result_status": "ERROR", "error": f"{type(e).__name__}: {e}"})
    finally:
        conn.close()


def run_isolated(pair, method, prep, models, timeout):
    ctx = mp.get_context("fork")
    shared = ctx.Array("d", len(PROGRESS), lock=False)
    recv, send = ctx.Pipe(duplex=False)
    t0 = time.perf_counter()
    p = ctx.Process(target=_child, args=(pair, method, prep, models, shared, send), daemon=True)
    p.start()
    send.close()
    rss_peak, ps = 0.0, psutil.Process(p.pid)
    row = None
    while time.perf_counter() - t0 < timeout:
        if recv.poll(0.05):
            try:
                row = recv.recv()
            except EOFError:  # child died without reporting (e.g. a crash inside C++ code)
                pass
            break
        try:
            rss_peak = max(rss_peak, ps.memory_info().rss / 2**20)
        except psutil.Error:
            pass
        if not p.is_alive() and not recv.poll():
            break
    wall = time.perf_counter() - t0
    if row is None:
        timed_out = p.is_alive()
        p.kill()
        p.join(1)
        stats = dict(zip(PROGRESS, list(shared)))
        row = {"result_status": "INCONCLUSIVE_TIME" if timed_out else "ERROR",
               "env_result": "wallclock_timeout" if timed_out else "crashed", "dd_built": True,
               "peak_retained_dd_nodes": int(stats["peak"]), "nodes_at_kill": int(stats["nodes"]),
               "error": None if timed_out else f"child exit code {p.exitcode}"}
        row.update(_stats_fields(stats))
    p.join(1)
    row["wall_s"] = wall
    row["peak_rss_mb"] = round(rss_peak, 1) if rss_peak else None
    return row


# ── sweep driver ──────────────────────────────────────────────────────────────

def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=_REPO, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _is_correct(status, reference):
    if status not in ("EQ", "NEQ") or reference == "unknown":
        return None
    return (status == "EQ") == (reference == "equivalent")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=list(SUITES), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="+", default=None,
                    help=f"default: the --models runs if given, else {' '.join(DEFAULT_METHODS)}")
    ap.add_argument("--models", nargs="+", default=[],
                    help="trained runs: runs/<group>/<id>/model.zip or model_<step>.zip "
                         "(env settings are read from the run's logs/config.json)")
    ap.add_argument("--pairs", nargs="+", default=None, help="only these pair ids")
    ap.add_argument("--identity-tolerance", type=float, default=None,
                    help="also accept 1 - |Tr(D)|/2^n <= tol as identity (MQT QCEC uses 1e-8)")
    ap.add_argument("--prep", nargs="+", default=["none", "sound", "original"],
                    help="none | sound | original | sound:k1=..,k2=..,nu=..,mu=..")
    ap.add_argument("--families", nargs="+", default=None)
    ap.add_argument("--max-qubits", type=int, default=None)
    ap.add_argument("--max-gates", type=int, default=None, help="skip pairs with more gates (m + m')")
    ap.add_argument("--reference", choices=["equivalent", "not_equivalent"], default=None,
                    help="only pairs with this reference verdict")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--rerun-eq", default=None,
                    help="only the (pair, method, prep) runs with result_status EQ in this jsonl "
                         "(identity audit of earlier tolerant-test runs)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    global TIMEOUT, IDENTITY_TOLERANCE
    TIMEOUT = args.timeout
    IDENTITY_TOLERANCE = args.identity_tolerance
    trained = [register_model(p) for p in args.models]
    if args.methods is None:
        args.methods = trained or DEFAULT_METHODS
    for m in args.methods:
        method_config(m)
    for pr in args.prep:
        if pr != "none":
            prep_kwargs(pr, 4)

    pairs = [p for p in SUITES[args.suite](args.families)
             if (args.max_qubits is None or p.num_qubits <= args.max_qubits)
             and (args.max_gates is None or p.qc1.size() + p.qc2.size() <= args.max_gates)
             and (args.reference is None or p.reference == args.reference)
             and (args.pairs is None or p.pair_id in args.pairs)]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["suite"], r["pair_id"], r["method"], r["prep"]))
    jobs = [(p, m, pr) for p in pairs for pr in args.prep for m in args.methods
            if (p.suite, p.pair_id, m, pr) not in done]
    if args.rerun_eq:
        with open(args.rerun_eq) as f:
            eq = {(r["suite"], r["pair_id"], r["method"], r["prep"]) for r in map(json.loads, f)
                  if r.get("result_status") == "EQ"}
        jobs = [(p, m, pr) for p, m, pr in jobs if (p.suite, p.pair_id, m, pr) in eq]
    print(f"{args.suite}: {len(pairs)} pairs, {len(jobs)} runs to do ({len(done)} already in {args.out})")
    if args.dry_run:
        return

    from sb3_contrib import MaskablePPO
    models = {m: MaskablePPO.load(os.path.join(_REPO, RL_MODELS[m]), device="cpu")
              for m in args.methods if m in RL_MODELS}
    models.update({m: MaskablePPO.load(TRAINED[m]["path"], device="cpu")
                   for m in args.methods if m in TRAINED})
    meta = {"host": socket.gethostname(), "git_commit": _git_commit(), "time_limit_s": args.timeout,
            "node_limit": NODE_LIMIT, "identity_tolerance": IDENTITY_TOLERANCE,
            "python": sys.version.split()[0]}

    with open(args.out, "a") as f:
        for k, (pair, method, prep) in enumerate(jobs):
            row = run_isolated(pair, method, prep, models, args.timeout)
            W, K = method_config(method)
            row = {"suite": pair.suite, "pair_id": pair.pair_id, "family": pair.family,
                   "num_qubits": pair.num_qubits, "mutation": pair.mutation,
                   "reference": pair.reference, "reference_source": pair.reference_source,
                   "method": method, "prep": prep, "W": W, "K": K,
                   "model_path": TRAINED.get(method, {}).get("path"),
                   **row, "is_correct": _is_correct(row.get("result_status"), pair.reference),
                   **meta, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{k + 1}/{len(jobs)}] {pair.pair_id:28s} {method:18s} {prep:8s} "
                  f"{row['result_status']:20s} peak={row.get('peak_retained_dd_nodes')} "
                  f"wall={row['wall_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
