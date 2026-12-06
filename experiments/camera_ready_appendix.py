"""
experiments/camera_ready_appendix.py
====================================
LaTeX table rows for the camera-ready appendix, generated from results/rebuttal/.

  .venv/bin/python experiments/camera_ready_appendix.py [OUTDIR]

Same conventions as camera_ready_outputs.py (tolerant identity check, "Proportional" =
QCEC's dynamic scheme, sound Cluster). The trained-variant tables (E11) use the strict
identity check of those runs, so their verified counts are lower bounds.
Writes app_<name>.tex (rows only) into OUTDIR (default results/rebuttal/camera_ready/).
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_ready_outputs import FAMILIES, R, load, load_qcec, ms, num, pct  # noqa: E402
from rebuttal_tables import _e11_runs, _read  # noqa: E402

SEEDS = [1525, 2024, 314, 7777, 9999]
NAME = {"Peaq": "\\keeper{}", "greedy_peek": "Greedy", "beam_b2": "Beam ($B=2$)",
        "beam_b4": "Beam ($B=4$)", "beam_b8": "Beam ($B=8$)", "lin_lookahead": "Lookahead",
        "lin_proportional_dyn": "Proportional", "lin_proportional": "Static proportional",
        "lin_naive": "Naive",
        "qcec_lookahead": "Lookahead, qubit order", "qcec_proportional_dyn": "Proportional, qubit order",
        "qcec_proportional": "Static prop., qubit order", "qcec_naive": "Naive, qubit order"}


def row(cells):
    return " & ".join(str(c) for c in cells) + " \\\\"


def frac(s):
    return f"{int(s.sum())}/{len(s)}"


def pk(x):
    """mean / max peak over solved runs."""
    y = x[x.solved].peak_retained_dd_nodes
    return (num(y.mean()), str(int(y.max()))) if len(y) else ("--", "--")


def eq(d):
    return d[d.reference == "equivalent"]


# ── seeds ─────────────────────────────────────────────────────────────────────

def seeds():
    b, r = eq(load("e1_mqtbench.jsonl")), eq(load("e1_random.jsonl"))
    out = []
    for s in SEEDS:
        x, y = b[b.method == f"rl_s{s}"], r[r.method == f"rl_s{s}"]
        xs, ys = x[x.solved].peak_retained_dd_nodes, y[y.solved].peak_retained_dd_nodes
        out.append(row([s, frac(x.solved), f"{xs.mean():.2f}", int(xs.max()), ms(1000 * x.time_total_s.mean()),
                        frac(y.solved), f"{ys.mean():.2f}", int(ys.max())]))
    return out


# ── Cluster ───────────────────────────────────────────────────────────────────

BOUNDS = [("sound", "Default"),
          ("sound:k1=1", "$\\kappa_1=1$"), ("sound:k1=3", "$\\kappa_1=3$"),
          ("sound:k2=2", "$\\kappa_2=2$"), ("sound:k2=4", "$\\kappa_2=4$"),
          ("sound:mu=2", "$\\mu=2$"), ("sound:mu=3", "$\\mu=3$"),
          ("sound:nu=1", "$\\nu=1$"), ("sound:nu=5", "$\\nu=5$"), ("sound:nu=n", "$\\nu=n$"),
          ("original", "Without blocking")]


def cluster_bounds():
    d = pd.concat([_read("e8_cluster_sweep.jsonl"), _read("e1_mqtbench.jsonl")])
    d = d[d.method == "greedy_peek"]
    out = []
    for prep, label in BOUNDS:
        g = d[d.prep == prep]
        ge, gn = g[g.reference == "equivalent"], g[g.reference == "not_equivalent"]
        out.append(row([label, f"{int(ge.fully_verified_by_prep.sum())}/{len(ge)}",
                        f"{100 * (1 - ge.num_gates_reduced.sum() / ge.num_gates_original.sum()):.1f}",
                        f"{int(gn.fully_verified_by_prep.sum())}/{len(gn)}",
                        int((g.is_correct == False).sum())]))  # noqa: E712
    return out


def cluster_schedulers():
    d, s = eq(load("e1_mqtbench.jsonl")), eq(load("e1_mqtbench.jsonl", "sound"))
    out = []
    for m in ["Peaq", "greedy_peek", "lin_lookahead", "lin_proportional_dyn", "lin_proportional", "lin_naive"]:
        x, y = d[d.m == m], s[s.m == m]
        built = y[y.dd_built.astype(bool)]
        out.append(row([NAME[m], frac(x.solved), *pk(x), ms(1000 * x.time_total_s.mean()),
                        ms(1000 * x.time_total_s.median()), frac(y.solved), *pk(built),
                        ms(1000 * y.time_total_s.mean()), ms(1000 * y.time_total_s.median())]))
    return out


def cluster_mutants():
    m = load("e2_mutants.jsonl", "sound")
    return int(m.fully_verified_by_prep.fillna(False).astype(bool).sum()), m.pair_id.nunique()


# ── MQT QCEC per family ───────────────────────────────────────────────────────

def qcec_families():
    d, q = eq(load("e1_mqtbench.jsonl")), eq(load_qcec("e3_qcec_mqtbench.jsonl"))
    out = []
    for fam, name in FAMILIES + [(None, "\\textbf{All}")]:
        g = d if fam is None else d[d.family == fam]
        h = q if fam is None else q[q.family == fam]
        qc = {m: h[h.method == m] for m in ["mqtqcec_default", "mqtqcec_default_nozx", "mqtqcec_alt_proportional"]}
        if fam is None:
            out.append("\\midrule")
        p = g[g.m == "Peaq"]
        out.append(row([name, g.pair_id.nunique(), *[frac(v.solved) for v in qc.values()],
                        ms(1000 * qc["mqtqcec_default"].time_total_s.median()),
                        *pk(g[g.m == "lin_proportional_dyn"]), *pk(p), ms(1000 * p.time_total_s.median())]))
    return out


# ── same-information baselines, optimality, memory ────────────────────────────

SAMEINFO = ["Peaq", "greedy_peek", "beam_b2", "beam_b4", "beam_b8", "lin_lookahead",
            "lin_proportional_dyn", "lin_proportional", "lin_naive"]
FRONTIER = ["qcec_lookahead", "qcec_proportional_dyn", "qcec_proportional", "qcec_naive"]


def same_info():
    suites = [eq(pd.concat([load("e1_mqtbench.jsonl"), load("e4_beam_mqtbench.jsonl")])),
              eq(load("e1_random.jsonl")), eq(load("e1_extrap.jsonl"))]
    out = []
    for m in SAMEINFO + ["\\midrule"] + FRONTIER:
        if m.startswith("\\"):
            out.append(m)
            continue
        cells = [NAME[m]]
        for d in suites:
            x = d[d.m == m]
            cells += [frac(x.solved), *pk(x)] if len(x) else ["--", "--", "--"]
        out.append(row(cells))
    return out


def optimality():
    ex = _read("e9_exact.jsonl")
    opt = ex[(ex.method == "exact_opt") & (ex.result_status == "EQ") & (ex.suite == "mqtbench")]
    opt = opt.set_index("pair_id").peak_retained_dd_nodes
    d = pd.concat([load("e1_mqtbench.jsonl"), load("e4_beam_mqtbench.jsonl")])
    d = d[d.solved & d.pair_id.isin(opt.index)].copy()
    d["gap"] = d.peak_retained_dd_nodes - d.pair_id.map(opt)
    out = []
    for m in SAMEINFO + ["\\midrule"] + FRONTIER:
        if m.startswith("\\"):
            out.append(m)
            continue
        g = d[d.m == m].gap
        out.append(row([NAME[m], len(g), f"{100 * (g == 0).mean():.1f}\\%", f"{g.mean():.2f}", int(g.max())]))
    n_try = ex[(ex.method == "exact_opt") & (ex.suite == "mqtbench")].pair_id.nunique()
    return out, len(opt), n_try


def memory():
    out = []
    for name, f in (("MQT Bench", "e1_mqtbench.jsonl"), ("Random", "e1_random.jsonl"),
                    ("21--30 qubits", "e1_extrap.jsonl")):
        d = eq(load(f))
        for m in ["Peaq", "greedy_peek", "lin_lookahead"]:
            g = d[(d.m == m) & d.solved]
            out.append(row([name if m == "Peaq" else "", NAME[m],
                            num(g.peak_retained_dd_nodes.mean()), int(g.peak_retained_dd_nodes.max()),
                            num(g.peak_peek_dd_nodes.mean()), f"{int(g.peak_peek_dd_nodes.max()):,}".replace(",", "{,}")]))
    return out


# ── mutants ───────────────────────────────────────────────────────────────────

def _outcome(g):
    n = len(g)
    return [n, pct((g.result_status == "NEQ").mean()), pct((g.result_status == "INCONCLUSIVE_NODES").mean()),
            pct(g.result_status.isin(["INCONCLUSIVE_TIME", "INCONCLUSIVE_STEPS"]).mean()),
            int(((g.result_status == "EQ") & (g.reference == "not_equivalent")).sum())]


def mutants():
    d = pd.concat([load("e2_mutants.jsonl"), load("e4_beam_mutants.jsonl")])
    s = load("e2_mutants.jsonl", "sound")
    out = [row([NAME[m], *_outcome(d[d.m == m])]) for m in SAMEINFO]
    out.append(row(["\\keeper{} \\& \\prepro{}", *_outcome(s[s.m == "Peaq"])]))
    out.append("\\midrule")
    out += [row([NAME[m], *_outcome(d[d.m == m])]) for m in FRONTIER]
    q = load_qcec("e3_qcec_mutants.jsonl")
    out.append("\\midrule")
    for m, name in (("mqtqcec_default", "MQT QCEC (default)"), ("mqtqcec_default_nozx", "MQT QCEC (no ZX)"),
                    ("mqtqcec_sim", "MQT QCEC (simulation)")):
        g = q[q.method == m]
        out.append(row([name, len(g), pct((g.result_status == "NEQ").mean()), "--",
                        pct((g.result_status == "INCONCLUSIVE_TIME").mean()),
                        int(((g.result_status == "EQ") & (g.reference == "not_equivalent")).sum())]))
    return out


MUT_NAMES = [("remove_k1", "Delete 1 gate"), ("remove_k3", "Delete 3 gates"), ("swap", "Swap CX arguments"),
             ("angle_1e-1pi", "$R_Z$ shift $10^{-1}\\pi$"), ("angle_1e-2pi", "$R_Z$ shift $10^{-2}\\pi$")]


def mutants_by_operator():
    d = load("e2_mutants.jsonl")
    q = load_qcec("e3_qcec_mutants.jsonl")
    out = []
    for mut, name in MUT_NAMES:
        p = d[(d.m == "Peaq") & (d.mutation == mut)]
        qd = q[(q.method == "mqtqcec_default") & (q.mutation == mut)]
        qs = q[(q.method == "mqtqcec_sim") & (q.mutation == mut)]
        out.append(row([name, p.pair_id.nunique(), pct((p.result_status == "NEQ").mean()),
                        f"{int((qd.result_status == 'NEQ').sum())}/{len(qd)}",
                        f"{int((qs.result_status == 'NEQ').sum())}/{len(qs)}"]))
    return out


# ── width extrapolation ───────────────────────────────────────────────────────

def extrap():
    d = eq(load("e1_extrap.jsonl"))
    q = eq(load_qcec("e1_extrap.jsonl"))
    out = []
    for fam, name in FAMILIES + [(None, "\\textbf{All}")]:
        g = d if fam is None else d[d.family == fam]
        h = q if fam is None else q[q.family == fam]
        if not len(g):
            continue
        if fam is None:
            out.append("\\midrule")
        out.append(row([name, g.pair_id.nunique(), frac(g[g.m == "Peaq"].solved), *pk(g[g.m == "Peaq"]),
                        *pk(g[g.m == "greedy_peek"]),
                        *[frac(g[g.m == m].solved) for m in ["lin_lookahead", "lin_proportional_dyn", "lin_naive"]],
                        *[frac(h[h.method == m].solved) for m in ["mqtqcec_default", "mqtqcec_default_nozx"]]]))
    return out


def scale():
    d, q = load("e7_scale.jsonl"), load_qcec("e3_qcec_scale.jsonl")
    out = []
    for fam, name in FAMILIES:
        g, h = d[d.family == fam], q[q.family == fam]
        if not len(g):
            continue
        p = g[g.m == "Peaq"]
        out.append(row([name, frac(p.solved), *pk(p), *pk(g[g.m == "greedy_peek"]),
                        frac(g[g.m == "lin_proportional_dyn"].solved), *pk(g[g.m == "lin_proportional_dyn"]),
                        *[frac(h[h.method == m].solved) for m in ["mqtqcec_default", "mqtqcec_default_nozx",
                                                                    "mqtqcec_alt_proportional_noopt"]],
                        f"{p.time_total_s.median():.1f}\\,s"]))
    return out


# ── distribution shift per target ─────────────────────────────────────────────

TARGETS = [("e6_transfer.jsonl", "e3_qcec_transfer.jsonl", [
               ("opt0", "Qiskit O0"), ("opt1", "Qiskit O1"), ("opt2", "Qiskit O2"), ("opt3", "Qiskit O3"),
               ("cz", "$\\{R_Z,\\sqrt{X},X,\\mathrm{CZ}\\}$"), ("rxrzcz", "$\\{R_X,R_Z,\\mathrm{CZ}\\}$"),
               ("rzz", "$\\{R_{ZZ},R_X,R_Y,R_Z\\}$")]),
           ("e6_arch.jsonl", "e3_qcec_arch.jsonl", [
               ("ibm_falcon_cx_heavyhex", "Heavy-hex, CX"), ("ibm_eagle_ecr_heavyhex", "Heavy-hex, ECR"),
               ("ibm_heron_cz_heavyhex", "Heavy-hex, CZ"), ("oqc_ecr_ring", "Ring, ECR"),
               ("rigetti_cz_grid", "Grid, $\\{R_X,R_Z,\\mathrm{CZ}\\}$"),
               ("ionq_rxx_all", "All-to-all, $R_{XX}$"), ("cx_line", "Line, CX")]),
           ("e6_tket.jsonl", "e3_qcec_tket.jsonl", [
               ("tket_full", "TKET FullPeephole"), ("tket_synth", "TKET Synthesise")])]
COMMON = ["Peaq", "greedy_peek", "lin_proportional_dyn", "lin_lookahead"]


def shift_targets():
    out = []
    for i, (ddf, qf, targets) in enumerate(TARGETS):
        d, q = eq(load(ddf)), eq(load_qcec(qf))
        if i:
            out.append("\\midrule")
        for mut, name in targets:
            g, h = d[d.mutation == mut], q[q.mutation == mut]
            ok = g[g.m.isin(COMMON)].groupby("pair_id").solved.all()
            c = g[g.pair_id.isin(ok[ok].index)]
            out.append(row([name, g.pair_id.nunique(),
                            *[pct(g[g.m == m].solved.mean()) for m in ["Peaq", "greedy_peek", "lin_proportional_dyn",
                                                                        "lin_lookahead"]],
                            *[pct(h[h.method == m].solved.mean()) for m in ["mqtqcec_default_nozx", "mqtqcec_default"]],
                            *[num(c[c.m == m].peak_retained_dd_nodes.mean()) for m in COMMON]]))
    return out


# ── trained variants (E11) ────────────────────────────────────────────────────

ABLATION = [("T0_control", "Control"), ("T3_no_peek", "No peeks"), ("T3s_no_peek", "No peeks, strict"),
            ("T3_no_match", "No matching"), ("T3s_no_match", "No matching, strict"),
            ("T3_no_col8", "No $\\Delta^{\\mathrm{peak}}$"), ("T3s_no_col8", "No $\\Delta^{\\mathrm{peak}}$, strict"),
            ("T3_no_peek_match", "No peeks/matching"), ("T3s_no_peek_match", "No peeks/matching, strict"),
            ("T5_fixtrace", "Trace scale fixed")]
SENSITIVITY = [("T0_control", "Control")] + [
    (f"{p}_x{f}", f"{lab} $\\times{f}$") for p, lab in
    (("T1_w_peak", "New peak (4)"), ("T1_w_growth", "Growth (0.25)"), ("T1_w_shrink", "Shrink (1)"),
     ("T1_w_trace", "Trace (0.75)"), ("T1_step_cost", "Step cost (0.01)"),
     ("T1b_terminal_peak", "Terminal peak (3)"), ("T1b_trace_gate", "Trace gate exp.\\ (2)"))
    for f in ("0.8", "1.2")] + [
    ("T2_W10_K4", "$W=10$"), ("T2_W40_K4", "$W=40$"), ("T2_W20_K0", "$K=0$"), ("T2_W20_K2", "$K=2$"),
    ("T2_W20_K8", "$K=8$")]
RANDOM_STRICT = ["random_784", "random_858"]  # final DD e^{i pi/4} I fails only the strict test


def _e11_cell(d, cfg, tag, suite="mqtbench"):
    x = d[(d.config == cfg) & (d.tag == tag) & (d.suite == suite)]
    if suite == "random":
        x = x[~x.pair_id.isin(RANDOM_STRICT)]
    if not len(x):
        return ["--", "--", "--"]
    per = x[x.solved].groupby("seed").peak_retained_dd_nodes.mean()
    return [x.seed.nunique(), f"{100 * x.solved.mean():.1f}", f"{per.mean():.1f}"]


def _e11_rows(rows):
    d = _e11_runs()
    d = d[d.reference == "equivalent"]
    out = []
    for cfg, name in rows:
        cells = [name]
        for tag in ("3000000", "5000000", "final"):
            cells += _e11_cell(d, cfg, tag)
        r = d[(d.config == cfg) & (d.tag == "final") & (d.suite == "random") & ~d.pair_id.isin(RANDOM_STRICT)]
        rs = r[r.solved].peak_retained_dd_nodes
        cells += [f"{rs.mean():.1f}", int(rs.max())] if len(rs) else ["--", "--"]
        out.append(row(cells))
    return out


def ablation():
    return _e11_rows(ABLATION)


def sensitivity():
    return _e11_rows(SENSITIVITY)


# ── frontier truncation ───────────────────────────────────────────────────────

def truncation():
    out = []
    for name, f in (("MQT Bench", "e1_mqtbench.jsonl"), ("Random", "e1_random.jsonl"),
                    ("MQT Bench", "e1_extrap.jsonl"), ("Recompiled", "e6_transfer.jsonl")):
        d = load(f)
        d = d[d.m == "Peaq"]
        front = d[["max_frontier_left", "max_frontier_right"]].max(axis=1)
        for _, g in d.groupby(d.num_qubits > 20):
            out.append(row([name, f"{g.num_qubits.min()}--{g.num_qubits.max()}", len(g),
                            f"{100 * g.truncation_steps.sum() / g.steps.sum():.1f}",
                            int((g.truncation_steps > 0).sum()),
                            f"{100 * g.peek_truncation_steps.sum() / g.steps.sum():.1f}", int(front[g.index].max())]))
    return out


TABLES = {"seeds": seeds, "cluster_bounds": cluster_bounds, "cluster_sched": cluster_schedulers,
          "qcec": qcec_families, "same_info": same_info, "memory": memory, "mutants": mutants,
          "mutants_op": mutants_by_operator, "extrap": extrap, "scale": scale, "shift": shift_targets,
          "ablation": ablation, "sensitivity": sensitivity, "truncation": truncation}


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "camera_ready")
    os.makedirs(outdir, exist_ok=True)
    for name, fn in TABLES.items():
        rows = fn()
        with open(os.path.join(outdir, f"app_{name}.tex"), "w") as f:
            f.write("\n".join(rows) + "\n")
    rows, n_opt, n_try = optimality()
    with open(os.path.join(outdir, "app_optimality.tex"), "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"optimality: exact minimum on {n_opt} of {n_try} pairs")
    print("Cluster false certificates on mutants: %d of %d" % cluster_mutants())
    print(f"wrote app_*.tex to {outdir}")


if __name__ == "__main__":
    main()
