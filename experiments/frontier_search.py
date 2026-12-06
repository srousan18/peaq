"""
experiments/frontier_search.py
==============================
Non-learned frontier schedulers on the same DD backend as Peaq (basic_checker.IdentityKeeper):

  beam_search      keeps the `width` best partial schedules (lexicographic: peak so far,
                   current size); each step expands the first `k` executable gates per side
                   of every kept schedule, i.e. the candidates Peaq peeks at (k = K = 4).
  exact_min_peak   minimum achievable peak over all dependency-respecting schedules, by a
                   bottleneck (minimax) Dijkstra over states (consumed prefix of G, of G').
                   The DD of a state depends only on the two consumed prefixes, not on the
                   order they were consumed in, so each state needs one multiplication.

Both report the same quantities as the RL harness: verdict, peak retained DD nodes on the
returned schedule, largest DD ever built (including discarded candidates), multiplications.
"""

import heapq
import math

from basic_checker import IdentityKeeper


class Frontier:
    """Dependency state of one circuit as per-qubit progress pointers.

    Gate g is executable iff, on every qubit it acts on, it is the next unconsumed gate.
    """

    def __init__(self, qc):
        self.gates = []
        for inst in qc.data:
            if inst.operation.name in ("barrier", "measure"):
                continue
            self.gates.append((inst.operation, tuple(qc.find_bit(q).index for q in inst.qubits)))
        self.n_qubits = qc.num_qubits
        self.chains = [[] for _ in range(self.n_qubits)]
        for g, (_, qubits) in enumerate(self.gates):
            for q in qubits:
                self.chains[q].append(g)

    def initial(self):
        return (0,) * self.n_qubits

    def executable(self, ptrs):
        out = set()
        for q, chain in enumerate(self.chains):
            if ptrs[q] < len(chain):
                g = chain[ptrs[q]]
                if all(ptrs[p] < len(self.chains[p]) and self.chains[p][ptrs[p]] == g
                       for p in self.gates[g][1]):
                    out.add(g)
        return sorted(out)

    def advance(self, ptrs, g):
        new = list(ptrs)
        for q in self.gates[g][1]:
            new[q] += 1
        return tuple(new)


def _size(dd):
    s = dd.size
    return s() if callable(s) else s


class _DD:
    """Thin wrapper over the IdentityKeeper's package: products with gate DDs and refcounts."""

    def __init__(self, n_qubits):
        self.keeper = IdentityKeeper(max_qubits=max(20, n_qubits))
        self.keeper.reset(n_qubits)
        self.pkg = self.keeper.dd_package
        self.multiplications = 0

    def identity(self):
        dd = self.pkg.identity()
        self.pkg.inc_ref_mat(dd)
        return dd

    def apply(self, dd, gate, qubits, left):
        op = self.keeper._get_gate_dd(gate, list(qubits))
        if left:
            new = self.pkg.matrix_multiply(op, dd)
        else:
            inv = self.pkg.conjugate_transpose(op)
            self.pkg.inc_ref_mat(inv)
            new = self.pkg.matrix_multiply(dd, inv)
            self.pkg.dec_ref_mat(inv)
        self.pkg.inc_ref_mat(new)
        if len(gate.params) > 0:  # parametric gate DDs are not cached by the keeper
            self.pkg.dec_ref_mat(op)
        self.multiplications += 1
        return new

    def release(self, dd):
        self.pkg.dec_ref_mat(dd)

    def is_identity(self, dd, tolerance=None):
        check = dd.is_identity
        if (check(up_to_global_phase=True) if callable(check) else bool(check)):
            return True
        if tolerance is None:
            return False
        tr = self.keeper._to_python_complex(self.pkg.trace(dd, self.keeper.num_qubits))
        return 1.0 - abs(tr) <= tolerance  # trace() is normalized by 2^n


def beam_search(qc1, qc2, width, k=4, node_limit=20000, stats=None, progress=None,
                identity_tolerance=None):
    stats = stats if stats is not None else {}
    L, R = Frontier(qc1), Frontier(qc2)
    dd = _DD(qc1.num_qubits)
    start = dd.identity()
    s0 = _size(start)
    beam = [(s0, s0, L.initial(), R.initial(), start)]  # (peak, size, ptrsL, ptrsR, dd)
    total = len(L.gates) + len(R.gates)
    peek_max = s0
    for step in range(total):
        children = {}
        for peak, _, lp, rp, cur in beam:
            for left, F, ptrs in ((True, L, lp), (False, R, rp)):
                for g in F.executable(ptrs)[:k]:
                    key = (F.advance(ptrs, g), rp) if left else (lp, F.advance(ptrs, g))
                    if key in children:  # same consumed prefixes -> same operator, keep lower peak
                        old = children[key]
                        new_peak = max(peak, old[1])
                        if new_peak < old[0]:
                            children[key] = (new_peak, old[1], *key, old[4])
                        continue
                    new = dd.apply(cur, *F.gates[g], left)
                    sz = _size(new)
                    peek_max = max(peek_max, sz)
                    children[key] = (max(peak, sz), sz, *key, new)
        for *_, cur in beam:
            dd.release(cur)
        ranked = sorted(children.values(), key=lambda c: (c[0], c[1], c[2], c[3]))
        beam = [c for c in ranked if c[1] <= node_limit][:width]
        for c in ranked:
            if not any(c is b for b in beam):
                dd.release(c[4])
        if progress is not None:
            progress(step + 1, beam[0][0] if beam else None, beam[0][1] if beam else None)
        if not beam:
            stats.update(peak_peek=peek_max, multiplications=dd.multiplications, steps=step + 1)
            return "exploded", min(c[0] for c in ranked)
        if step % 50 == 0:
            dd.pkg.garbage_collect()
    peak, _, _, _, final = beam[0]
    equivalent = dd.is_identity(final, identity_tolerance)
    for *_, cur in beam:
        dd.release(cur)
    stats.update(peak_peek=peek_max, multiplications=dd.multiplications, steps=total)
    return ("solved" if equivalent else "failed"), peak


def exact_min_peak(qc1, qc2, max_states=200_000, stats=None, identity_tolerance=None):
    """Optimal peak, or ("state_limit", best lower bound) if more than max_states states are needed."""
    stats = stats if stats is not None else {}
    L, R = Frontier(qc1), Frontier(qc2)
    dd = _DD(qc1.num_qubits)
    start = (L.initial(), R.initial())
    terminal = (tuple(len(c) for c in L.chains), tuple(len(c) for c in R.chains))
    open_dd = {start: dd.identity()}
    sizes = {start: _size(open_dd[start])}
    best = {start: sizes[start]}
    heap = [(sizes[start], start)]
    closed = set()
    while heap:
        b, key = heapq.heappop(heap)
        if key in closed or b > best.get(key, math.inf):
            continue
        closed.add(key)
        cur = open_dd.pop(key)
        if key == terminal:
            equivalent = dd.is_identity(cur, identity_tolerance)
            dd.release(cur)
            for d in open_dd.values():
                dd.release(d)
            stats.update(states=len(closed), multiplications=dd.multiplications,
                         peak_peek=max(sizes.values()))
            return ("solved" if equivalent else "failed"), b
        if len(closed) > max_states:
            dd.release(cur)
            for d in open_dd.values():
                dd.release(d)
            stats.update(states=len(closed), multiplications=dd.multiplications,
                         peak_peek=max(sizes.values()))
            return "state_limit", b
        lp, rp = key
        for left, F, ptrs in ((True, L, lp), (False, R, rp)):
            for g in F.executable(ptrs):
                child = (F.advance(ptrs, g), rp) if left else (lp, F.advance(ptrs, g))
                if child in closed:
                    continue
                if child not in sizes:
                    new = dd.apply(cur, *F.gates[g], left)
                    sizes[child] = _size(new)
                    open_dd[child] = new
                nb = max(b, sizes[child])
                if nb < best.get(child, math.inf):
                    best[child] = nb
                    heapq.heappush(heap, (nb, child))
        dd.release(cur)
        if len(closed) % 2000 == 0:
            dd.pkg.garbage_collect()
    raise RuntimeError("terminal state unreachable")
