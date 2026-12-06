"""
Functional cluster profiler for QASM circuit pairs.

This is an analytical pre-check/profiling tool. It does not run the RL keeper
and does not require sb3_contrib. It answers:

  1. How many single-qubit separator segments match directly?
  2. How many small two-qubit anchored clusters match directly?

The anchored cluster rule is:
  cluster = immediate 1q segment(s) before an aligned 2q anchor
          + the aligned 2q anchor
          + immediate 1q segment(s) after the anchor

The cluster is compared by its local unitary on the anchor qubits, up to
global phase. Verified cluster gates can be stripped before a DD checker.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


@dataclass(frozen=True)
class GateRef:
    op: object
    qubits: tuple[int, ...]


@dataclass
class ClusterResult:
    anchor_pos: int
    qubits: tuple[int, ...]
    ok: bool
    indices1: set[int]
    indices2: set[int]
    reason: str = ""
    anchors1: tuple[int, ...] = ()
    anchors2: tuple[int, ...] = ()


def to_flat(qc: QuantumCircuit) -> list[GateRef]:
    qmap = {q: i for i, q in enumerate(qc.qubits)}
    return [
        GateRef(inst.operation, tuple(qmap[q] for q in inst.qubits))
        for inst in qc.data
    ]


def phase_equal(u1: np.ndarray, u2: np.ndarray, tol: float = 1e-7) -> bool:
    """Return True iff u1 == exp(i phi) * u2."""
    if u1.shape != u2.shape:
        return False

    m = u1 @ u2.conj().T
    pivot = np.unravel_index(np.argmax(np.abs(m)), m.shape)
    if abs(m[pivot]) < tol:
        return False

    phi = m[pivot] / abs(m[pivot])
    return bool(np.allclose(m, phi * np.eye(m.shape[0]), atol=tol))


def local_unitary(flat: list[GateRef], indices: set[int], support: tuple[int, ...]) -> np.ndarray:
    """Build the local unitary for selected gates, preserving global order."""
    if not indices:
        return np.eye(2 ** len(support), dtype=complex)

    local = {q: i for i, q in enumerate(support)}
    qc = QuantumCircuit(len(support))
    for i in sorted(indices):
        gate = flat[i]
        qc.append(gate.op, [local[q] for q in gate.qubits])
    return Operator(qc).data


def one_qubit_unitary(flat: list[GateRef], indices: list[int]) -> np.ndarray:
    qc = QuantumCircuit(1)
    for i in indices:
        qc.append(flat[i].op, [0])
    return Operator(qc).data if indices else np.eye(2, dtype=complex)


def single_qubit_segments(flat: list[GateRef], n_qubits: int) -> tuple[dict[int, list[list[int]]], dict[int, list[int]]]:
    """Split each qubit timeline into 1q segments separated by multi-qubit gates."""
    segments = {q: [] for q in range(n_qubits)}
    dividers = {q: [] for q in range(n_qubits)}
    current = {q: [] for q in range(n_qubits)}

    for i, gate in enumerate(flat):
        if len(gate.qubits) == 1:
            current[gate.qubits[0]].append(i)
        else:
            for q in gate.qubits:
                segments[q].append(current[q])
                current[q] = []
                dividers[q].append(i)

    for q in range(n_qubits):
        segments[q].append(current[q])

    return segments, dividers


def profile_single_qubit_segments(
    flat1: list[GateRef],
    flat2: list[GateRef],
    n_qubits: int,
    tol: float,
    sound: bool = False,
    exclude1: frozenset[int] = frozenset(),
    exclude2: frozenset[int] = frozenset(),
) -> dict[str, object]:
    """
    Match 1q segments position by position on each qubit.

    sound=True only strips segments that are a prefix or suffix of the qubit
    timeline and share no gate with exclude1/exclude2 (the gates already
    stripped by the anchor pass). Such a segment commutes to the front (back) of
    both circuits, so removing an equal pair cannot change the verdict. Deleting
    equal middle segments is not sound: CX01; RZ(q1); CX01 vs CX10; RZ(q1); CX10
    are not equivalent, but both residuals become the identity.
    """
    segs1, divs1 = single_qubit_segments(flat1, n_qubits)
    segs2, divs2 = single_qubit_segments(flat2, n_qubits)

    found = verified = misaligned = 0
    saved1: set[int] = set()
    saved2: set[int] = set()
    by_kind = Counter()
    fail_examples = []

    for q in range(n_qubits):
        if len(divs1[q]) != len(divs2[q]):
            misaligned += 1
            continue

        k = len(divs1[q])
        for j, (idx1, idx2) in enumerate(zip(segs1[q], segs2[q])):
            if not idx1 and not idx2:
                continue

            kind = "pre" if j == 0 else ("post" if j == k else "mid")
            if sound and (kind == "mid" or set(idx1) & exclude1 or set(idx2) & exclude2):
                continue
            found += 1
            by_kind[f"{kind}_found"] += 1
            ok = phase_equal(one_qubit_unitary(flat1, idx1), one_qubit_unitary(flat2, idx2), tol)
            if ok:
                verified += 1
                by_kind[f"{kind}_verified"] += 1
                saved1.update(idx1)
                saved2.update(idx2)
            elif len(fail_examples) < 8:
                fail_examples.append((q, kind, len(idx1), len(idx2)))

    return {
        "found": found,
        "verified": verified,
        "misaligned_qubits": misaligned,
        "saved1": saved1,
        "saved2": saved2,
        "by_kind": by_kind,
        "fail_examples": fail_examples,
    }


def two_qubit_anchors(flat: list[GateRef]) -> list[int]:
    return [i for i, gate in enumerate(flat) if len(gate.qubits) == 2]


def anchor_support(flat: list[GateRef], anchor: int) -> tuple[int, ...]:
    """Canonical support for anchor matching. Allows reversed CNOT direction."""
    return tuple(sorted(flat[anchor].qubits))


def collect_anchor_cluster(flat: list[GateRef], anchor: int, consumed: set[int]) -> set[int]:
    """Collect unconsumed immediate 1q context around a 2q anchor."""
    anchor_gate = flat[anchor]
    cluster = {anchor}

    for q in anchor_gate.qubits:
        # Backward: the current 1q segment since the previous 2q gate on q.
        i = anchor - 1
        while i >= 0:
            gate = flat[i]
            if q not in gate.qubits:
                i -= 1
                continue
            if len(gate.qubits) != 1:
                break
            if i not in consumed:
                cluster.add(i)
            i -= 1

        # Forward: the current 1q segment until the next 2q gate on q.
        i = anchor + 1
        while i < len(flat):
            gate = flat[i]
            if q not in gate.qubits:
                i += 1
                continue
            if len(gate.qubits) != 1:
                break
            if i not in consumed:
                cluster.add(i)
            i += 1

    return cluster


def collect_anchor_block_cluster(
    flat: list[GateRef],
    anchors: list[int],
    consumed: set[int],
) -> tuple[set[int], tuple[int, ...]]:
    """
    Collect a local cluster around one or more adjacent anchors on the same support.

    This handles common decompositions such as:
      rzz(theta)        -> cx; rz(theta); cx
      cz plus basis     -> cx plus local basis corrections

    The support is the union of anchor qubits. The cluster contains:
      - all unconsumed gates inside the anchor span whose qubits stay in support
      - immediate 1q context before the first anchor on each support qubit
      - immediate 1q context after the last anchor on each support qubit
    """
    if not anchors:
        return set(), ()

    first = min(anchors)
    last = max(anchors)
    support = tuple(sorted({q for a in anchors for q in flat[a].qubits}))
    support_set = set(support)
    cluster: set[int] = set()

    for i in range(first, last + 1):
        if i in consumed:
            continue
        gate_qubits = set(flat[i].qubits)
        if gate_qubits and gate_qubits <= support_set:
            cluster.add(i)

    for q in support:
        i = first - 1
        while i >= 0:
            gate = flat[i]
            if q not in gate.qubits:
                i -= 1
                continue
            if len(gate.qubits) != 1:
                break
            if i not in consumed:
                cluster.add(i)
            i -= 1

        i = last + 1
        while i < len(flat):
            gate = flat[i]
            if q not in gate.qubits:
                i += 1
                continue
            if len(gate.qubits) != 1:
                break
            if i not in consumed:
                cluster.add(i)
            i += 1

    return cluster, support



def profile_anchor_clusters(
    flat1: list[GateRef],
    flat2: list[GateRef],
    tol: float,
) -> dict[str, object]:
    anchors1 = two_qubit_anchors(flat1)
    anchors2 = two_qubit_anchors(flat2)

    consumed1: set[int] = set()
    consumed2: set[int] = set()
    results: list[ClusterResult] = []

    for pos, (a1, a2) in enumerate(zip(anchors1, anchors2)):
        s1 = anchor_support(flat1, a1)
        s2 = anchor_support(flat2, a2)
        if s1 != s2:
            results.append(ClusterResult(pos, s1, False, {a1}, {a2}, f"support mismatch {s1} != {s2}"))
            continue

        c1 = collect_anchor_cluster(flat1, a1, consumed1)
        c2 = collect_anchor_cluster(flat2, a2, consumed2)
        support = s1
        ok = phase_equal(local_unitary(flat1, c1, support), local_unitary(flat2, c2, support), tol)
        results.append(ClusterResult(pos, support, ok, c1, c2, anchors1=(a1,), anchors2=(a2,)))
        if ok:
            consumed1.update(c1)
            consumed2.update(c2)

    extra_anchors = abs(len(anchors1) - len(anchors2))
    return {
        "anchors1": anchors1,
        "anchors2": anchors2,
        "extra_anchors": extra_anchors,
        "results": results,
        "saved1": consumed1,
        "saved2": consumed2,
    }


def profile_grouped_anchor_clusters(
    flat1: list[GateRef],
    flat2: list[GateRef],
    tol: float,
    max_group1: int = 2,
    max_group2: int = 3,
    max_multi_support_span: int = 3,
    max_multi_support_qubits: int = 4,
    sound: bool = False,
) -> dict[str, object]:
    """
    Greedy grouped anchor matching.

    Compared with profile_anchor_clusters(), this can match one anchor on one
    side against multiple anchors on the other side as long as all anchors in
    the candidate groups share the same canonical support.

    When same-support matching fails, a multi-support fallback groups up to
    max_multi_support_span consecutive anchors whose UNION qubit set matches
    on both sides and stays within max_multi_support_qubits. This catches
    cases like BV (all oracle CZs share the ancilla) and graphstate (triangle
    of CZs that share each qubit pairwise).

    sound=True blocks the qubits of every anchor left unmatched, on both sides,
    and never strips a later cluster touching a blocked qubit. Every stripped
    cluster is then a prefix of the remaining circuit on its support in both
    circuits: U_G = R U_C and U_G' = R' U_C', so U_C ~ U_C' gives
    U_G U_G'^dag ~ R R'^dag. Without blocking, a match after a failure is not
    justified: CX01; CX01; CX01 (= CX01) vs CX10; CX01; CX10 (= SWAP) would be
    reduced to two identity residuals.
    """
    anchors1 = two_qubit_anchors(flat1)
    anchors2 = two_qubit_anchors(flat2)
    consumed1: set[int] = set()
    consumed2: set[int] = set()
    blocked: set[int] = set()
    results: list[ClusterResult] = []

    i = 0
    j = 0
    pos = 0
    while i < len(anchors1) and j < len(anchors2):
        matched = None
        best_failure = None

        for width1 in range(1, max_group1 + 1):
            cand1 = anchors1[i : i + width1]
            if len(cand1) != width1:
                continue
            supports1 = {anchor_support(flat1, a) for a in cand1}
            if len(supports1) != 1:
                continue
            support = next(iter(supports1))
            if sound and blocked & set(support):
                continue

            for width2 in range(1, max_group2 + 1):
                cand2 = anchors2[j : j + width2]
                if len(cand2) != width2:
                    continue
                supports2 = {anchor_support(flat2, a) for a in cand2}
                if supports2 != {support}:
                    continue

                c1, support1 = collect_anchor_block_cluster(flat1, cand1, consumed1)
                c2, support2 = collect_anchor_block_cluster(flat2, cand2, consumed2)
                if support1 != support2:
                    continue

                ok = phase_equal(local_unitary(flat1, c1, support), local_unitary(flat2, c2, support), tol)
                reason = "unitary mismatch"
                failure = ClusterResult(
                    pos,
                    support,
                    False,
                    c1,
                    c2,
                    reason,
                    anchors1=tuple(cand1),
                    anchors2=tuple(cand2),
                )
                best_failure = best_failure or failure
                if ok:
                    matched = ClusterResult(
                        pos,
                        support,
                        True,
                        c1,
                        c2,
                        anchors1=tuple(cand1),
                        anchors2=tuple(cand2),
                    )
                    break
            if matched is not None:
                break

        # Multi-support fallback: group consecutive anchors whose UNION qubit
        # set is the same on both sides and fits within the size limit. This
        # handles circuits like BV (oracle CZs share an ancilla) and graphstate
        # (triangle of CZs where each qubit is shared by two anchors).
        if matched is None and max_multi_support_span >= 2:
            outer_break = False
            for span1 in range(1, max_multi_support_span + 1):
                if outer_break:
                    break
                for span2 in range(1, max_multi_support_span + 1):
                    if span1 == 1 and span2 == 1:
                        continue
                    cand1 = anchors1[i : i + span1]
                    cand2 = anchors2[j : j + span2]
                    if len(cand1) < span1 or len(cand2) < span2:
                        continue

                    ms_qubits1 = frozenset(q for a in cand1 for q in flat1[a].qubits)
                    ms_qubits2 = frozenset(q for a in cand2 for q in flat2[a].qubits)
                    if ms_qubits1 != ms_qubits2:
                        continue
                    if len(ms_qubits1) > max_multi_support_qubits:
                        continue
                    if sound and blocked & ms_qubits1:
                        continue

                    ms_support = tuple(sorted(ms_qubits1))
                    ms_c1, _ = collect_anchor_block_cluster(flat1, list(cand1), consumed1)
                    ms_c2, _ = collect_anchor_block_cluster(flat2, list(cand2), consumed2)

                    ms_ok = phase_equal(
                        local_unitary(flat1, ms_c1, ms_support),
                        local_unitary(flat2, ms_c2, ms_support),
                        tol,
                    )
                    if ms_ok:
                        matched = ClusterResult(
                            pos,
                            ms_support,
                            True,
                            ms_c1,
                            ms_c2,
                            anchors1=tuple(cand1),
                            anchors2=tuple(cand2),
                        )
                        outer_break = True
                        break

        if matched is not None:
            results.append(matched)
            consumed1.update(matched.indices1)
            consumed2.update(matched.indices2)
            i += len(matched.anchors1)
            j += len(matched.anchors2)
        else:
            s1 = anchor_support(flat1, anchors1[i])
            s2 = anchor_support(flat2, anchors2[j])
            if best_failure is None:
                best_failure = ClusterResult(
                    pos,
                    s1,
                    False,
                    {anchors1[i]},
                    {anchors2[j]},
                    f"support mismatch {s1} != {s2}",
                    anchors1=(anchors1[i],),
                    anchors2=(anchors2[j],),
                )
            results.append(best_failure)
            if sound:
                blocked.update(flat1[anchors1[i]].qubits)
                blocked.update(flat2[anchors2[j]].qubits)
            i += 1
            j += 1
        pos += 1

    while i < len(anchors1):
        support = anchor_support(flat1, anchors1[i])
        results.append(
            ClusterResult(
                pos,
                support,
                False,
                {anchors1[i]},
                set(),
                "unmatched left anchor",
                anchors1=(anchors1[i],),
            )
        )
        i += 1
        pos += 1

    while j < len(anchors2):
        support = anchor_support(flat2, anchors2[j])
        results.append(
            ClusterResult(
                pos,
                support,
                False,
                set(),
                {anchors2[j]},
                "unmatched right anchor",
                anchors2=(anchors2[j],),
            )
        )
        j += 1
        pos += 1

    return {
        "anchors1": anchors1,
        "anchors2": anchors2,
        "extra_anchors": abs(len(anchors1) - len(anchors2)),
        "results": results,
        "saved1": consumed1,
        "saved2": consumed2,
    }


def gate_counter(flat: list[GateRef], indices: set[int]) -> Counter:
    return Counter(flat[i].op.name for i in indices)


def build_reduced_circuit(flat: list[GateRef], n_qubits: int, skip: set[int]) -> QuantumCircuit:
    """Return a circuit with selected flat indices removed."""
    qc = QuantumCircuit(n_qubits)
    for i, gate in enumerate(flat):
        if i not in skip:
            qc.append(gate.op, list(gate.qubits))
    return qc


def preprocess_functional_clusters(
    qc1: QuantumCircuit,
    qc2: QuantumCircuit,
    tol: float = 1e-7,
    max_multi_support_span: int = 3,
    max_multi_support_qubits: int = 4,
    sound: bool = False,
    max_group1: int = 2,
    max_group2: int = 3,
) -> dict[str, object]:
    """
    Strip analytically verified functional clusters and 1q segments.

    This is the integration hook for a keeper/DD pipeline:
      result = preprocess_functional_clusters(qc1, qc2, sound=True)
      run keeper on result["reduced_qc1"], result["reduced_qc2"]

    If both reduced circuits are empty, the pair is analytically equivalent
    and no DD fallback is needed.

    sound=False reproduces the submitted (AAAI-27) results. It can strip gates
    whose removal changes the verdict of the residual check; fully_verified
    certificates are unaffected (they imply no anchor match failed). Use
    sound=True for any new result.
    """
    if qc1.num_qubits != qc2.num_qubits:
        raise ValueError(f"qubit mismatch: {qc1.num_qubits} != {qc2.num_qubits}")

    flat1 = to_flat(qc1)
    flat2 = to_flat(qc2)
    anch = profile_grouped_anchor_clusters(
        flat1, flat2, tol,
        max_group1=max_group1,
        max_group2=max_group2,
        max_multi_support_span=max_multi_support_span,
        max_multi_support_qubits=max_multi_support_qubits,
        sound=sound,
    )
    seg = profile_single_qubit_segments(
        flat1, flat2, qc1.num_qubits, tol, sound=sound,
        exclude1=frozenset(anch["saved1"]), exclude2=frozenset(anch["saved2"]),
    )

    skip1 = set(seg["saved1"]) | set(anch["saved1"])
    skip2 = set(seg["saved2"]) | set(anch["saved2"])
    reduced_qc1 = build_reduced_circuit(flat1, qc1.num_qubits, skip1)
    reduced_qc2 = build_reduced_circuit(flat2, qc2.num_qubits, skip2)

    verified_clusters = sum(1 for r in anch["results"] if r.ok)
    failed_clusters = sum(1 for r in anch["results"] if not r.ok)

    return {
        "reduced_qc1": reduced_qc1,
        "reduced_qc2": reduced_qc2,
        "flat1": flat1,
        "flat2": flat2,
        "segments": seg,
        "clusters": anch,
        "skip1": skip1,
        "skip2": skip2,
        "n_segments_found": seg["found"],
        "n_segments_verified": seg["verified"],
        "n_clusters_found": len(anch["results"]),
        "n_clusters_verified": verified_clusters,
        "n_clusters_failed": failed_clusters,
        "gates_saved_qc1": len(skip1),
        "gates_saved_qc2": len(skip2),
        "remaining_gates_qc1": reduced_qc1.size(),
        "remaining_gates_qc2": reduced_qc2.size(),
        "fully_verified": reduced_qc1.size() == 0 and reduced_qc2.size() == 0,
        "sound": sound,
    }


def print_profile(
    path1: str,
    path2: str,
    tol: float,
    max_multi_support_span: int = 3,
    max_multi_support_qubits: int = 4,
    sound: bool = False,
) -> None:
    qc1 = QuantumCircuit.from_qasm_file(path1)
    qc2 = QuantumCircuit.from_qasm_file(path2)
    print(qc1)
    print(qc2)
    if qc1.num_qubits != qc2.num_qubits:
        raise ValueError(f"qubit mismatch: {qc1.num_qubits} != {qc2.num_qubits}")

    flat1 = to_flat(qc1)
    flat2 = to_flat(qc2)

    print(f"QC1: {path1}  qubits={qc1.num_qubits} gates={len(flat1)}")
    print(f"QC2: {path2}  qubits={qc2.num_qubits} gates={len(flat2)}")
    print(f"Gate mix QC1: {dict(Counter(g.op.name for g in flat1))}")
    print(f"Gate mix QC2: {dict(Counter(g.op.name for g in flat2))}")

    anch = profile_grouped_anchor_clusters(
        flat1, flat2, tol,
        max_multi_support_span=max_multi_support_span,
        max_multi_support_qubits=max_multi_support_qubits,
        sound=sound,
    )
    seg = profile_single_qubit_segments(
        flat1, flat2, qc1.num_qubits, tol, sound=sound,
        exclude1=frozenset(anch["saved1"]), exclude2=frozenset(anch["saved2"]),
    )
    print(f"\n[Single-qubit segments]{'  (sound mode)' if sound else ''}")
    print(f"segments verified: {seg['verified']}/{seg['found']}  misaligned_qubits={seg['misaligned_qubits']}")
    print(f"gates saved: QC1 {len(seg['saved1'])}/{len(flat1)}  QC2 {len(seg['saved2'])}/{len(flat2)}")
    print(f"by kind: {dict(seg['by_kind'])}")
    if seg["fail_examples"]:
        print(f"first failures: {seg['fail_examples']}")

    verified_clusters = [r for r in anch["results"] if r.ok]
    failed_clusters = [r for r in anch["results"] if not r.ok]
    multi_support_verified = [r for r in verified_clusters if len(r.qubits) > 2]
    saved1 = anch["saved1"]
    saved2 = anch["saved2"]

    print("\n[Grouped two-qubit anchored clusters]")
    print(
        "anchors aligned: "
        f"{min(len(anch['anchors1']), len(anch['anchors2']))} "
        f"(QC1={len(anch['anchors1'])}, QC2={len(anch['anchors2'])}, extra={anch['extra_anchors']})"
    )
    print(f"clusters verified: {len(verified_clusters)}/{len(anch['results'])}"
          + (f"  (multi-support: {len(multi_support_verified)})" if multi_support_verified else ""))
    print(f"gates saved: QC1 {len(saved1)}/{len(flat1)}  QC2 {len(saved2)}/{len(flat2)}")
    print(f"remaining gates: QC1 {len(flat1) - len(saved1)}  QC2 {len(flat2) - len(saved2)}")
    print(f"saved gate mix QC1: {dict(gate_counter(flat1, saved1))}")
    print(f"saved gate mix QC2: {dict(gate_counter(flat2, saved2))}")

    size_hist = Counter((len(r.anchors1), len(r.anchors2)) for r in verified_clusters)
    print(f"verified cluster anchor-span pairs: {dict(sorted(size_hist.items()))}")
    if failed_clusters:
        examples = [
            (r.anchor_pos, r.qubits, len(r.indices1), len(r.indices2), r.reason)
            for r in failed_clusters[:8]
        ]
        print(f"first failed clusters: {examples}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile analytical functional clusters in two QASM circuits.")
    parser.add_argument("qc1")
    parser.add_argument("qc2")
    parser.add_argument("--tol", type=float, default=1e-7)
    parser.add_argument(
        "--max-multi-support-span", type=int, default=3,
        help="Max consecutive anchors to group in multi-support fallback (default 3).",
    )
    parser.add_argument(
        "--max-multi-support-qubits", type=int, default=4,
        help="Max qubit count for multi-support clusters (default 4).",
    )
    parser.add_argument(
        "--sound", action="store_true",
        help="Only strip clusters/segments whose removal provably preserves the verdict.",
    )
    args = parser.parse_args()
    print_profile(
        args.qc1, args.qc2, args.tol,
        max_multi_support_span=args.max_multi_support_span,
        max_multi_support_qubits=args.max_multi_support_qubits,
        sound=args.sound,
    )


if __name__ == "__main__":
    main()
