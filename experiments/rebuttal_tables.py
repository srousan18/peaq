"""
experiments/rebuttal_tables.py
==============================
Markdown summary tables from the JSONL results in results/rebuttal/.

  .venv/bin/python experiments/rebuttal_tables.py e11          # trained-run sensitivity (cluster)
  .venv/bin/python experiments/rebuttal_tables.py all > results/rebuttal/tables.md

Conventions: peaks are averaged over solved (EQ) runs and always reported with the
solve rate; "n/N" counts runs; Peaq aggregates are means over seeds with the spread
(sd across seed means) in brackets.
"""

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(_REPO, "results", "rebuttal")


def _read(pattern):
    files = sorted(glob.glob(os.path.join(R, pattern)))
    return pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True) if files else pd.DataFrame()


def md(df, floatfmt=1):
    """Plain markdown table (no tabulate dependency)."""
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(lines)


# ── E11: trained-run sensitivity ──────────────────────────────────────────────

E11_LABELS = {
    "T0_control": "control (submitted setup, cluster-trained)",
    "T1_w_peak": "step: new-peak penalty (4)", "T1_w_growth": "step: growth penalty (0.25)",
    "T1_w_shrink": "step: shrink reward (1)", "T1_w_trace": "step: trace reward (0.75)",
    "T1_step_cost": "step: step cost (0.01)", "T1b_terminal_peak": "terminal: peak weight (3)",
    "T1b_trace_gate": "trace gate exponent (2)",
}


def _e11_runs():
    d = _read("e11/*/*.jsonl")
    m = d.method.str.extract(r"^(?P<run>.+)_s(?P<seed>\d+)@(?P<tag>\w+)$")
    d = pd.concat([d, m], axis=1)
    d["config"] = d.run
    d["solved"] = d.result_status == "EQ"
    return d


def _per_seed(d):
    g = d.groupby(["config", "seed", "tag", "suite"])
    out = g.agg(n=("solved", "size"), solved=("solved", "sum"),
                mean_peak=("peak_retained_dd_nodes", lambda s: s[d.loc[s.index, "solved"]].mean()),
                max_peak=("peak_retained_dd_nodes", lambda s: s[d.loc[s.index, "solved"]].max()),
                mean_log=("peak_retained_dd_nodes", lambda s: np.log1p(s[d.loc[s.index, "solved"]]).mean()))
    return out.reset_index()


def e11_table(tag="final", suite="mqtbench"):
    s = _per_seed(_e11_runs())
    s = s[(s.tag == tag) & (s.suite == suite)]
    rows = []
    for cfg, g in s.groupby("config"):
        rows.append({"config": cfg, "seeds": len(g),
                     "solved": f"{int(g.solved.sum())}/{int(g.n.sum())}",
                     "mean peak": g.mean_peak.mean(), "(sd)": g.mean_peak.std(ddof=1) if len(g) > 1 else np.nan,
                     "max peak": int(g.max_peak.max()), "mean log(1+p)": g.mean_log.mean()})
    return pd.DataFrame(rows)


def report_e11():
    for suite, tags in (("mqtbench", ["3000000", "5000000", "final"]), ("random", ["final"])):
        for tag in tags:
            t = e11_table(tag, suite)
            if len(t):
                n_pairs = {"mqtbench": "156 equivalent MQT Bench pairs", "random": "969 random pairs"}[suite]
                print(f"\n### E11 trained runs @ {tag} steps, {n_pairs} (no Cluster)\n")
                print(md(t, 2))


# ── laptop suites (E1-E9) ─────────────────────────────────────────────────────

# qcec_proportional_dyn = MQT QCEC's proportional scheme ported exactly into our backend;
# qcec_proportional = the manuscript's static-ratio variant.
DD_METHODS_ORDER = ["Peaq", "greedy_peek", "beam_b4", "beam_b8", "qcec_lookahead", "qcec_proportional_dyn",
                    "qcec_proportional", "qcec_naive"]


def _label(method):
    return "Peaq" if method.startswith("rl_") else method


def _with_certified_references(d):
    """Pairs whose reference QCEC could not decide count as equivalent if any exact DD run
    proved equivalence (an EQ verdict of the alternating DD construction is a certificate)."""
    d = d.copy()
    unknown = d.reference == "unknown"
    proved = set(d[unknown & (d.result_status == "EQ") & ~d.method.str.startswith("mqtqcec")].pair_id)
    d.loc[unknown & d.pair_id.isin(proved), "reference"] = "equivalent"
    return d


def _summary(d, by="m"):
    d = d.assign(solved=d.result_status == "EQ")
    g = d.groupby(by)
    out = pd.DataFrame({
        "solved": g.solved.sum().astype(int).astype(str) + "/" + g.solved.size().astype(str),
        "mean peak": g.apply(lambda x: x.loc[x.solved, "peak_retained_dd_nodes"].mean()),
        "max peak": g.apply(lambda x: x.loc[x.solved, "peak_retained_dd_nodes"].max()),
        "mean time (ms)": g.time_total_s.mean() * 1000,
    })
    return out


def _suite(pattern, prep="none"):
    d = _with_certified_references(_read(pattern))
    d = d[d.prep == prep].copy()
    d["m"] = d.method.map(_label)
    return d


def report_learning():
    print("\n### Learned vs non-learned schedulers on equivalent pairs (no Cluster)\n")
    blocks = [("MQT Bench (156)", "e1_mqtbench.jsonl", "e4_beam_mqtbench.jsonl"),
              ("random (969)", "e1_random.jsonl", None),
              ("21-30 qubits", "e1_extrap.jsonl", None),
              ("transfer (343)", "e6_transfer.jsonl", None)]
    rows = []
    for name, main, extra in blocks:
        d = _suite(main)
        if extra:
            d = pd.concat([d, _suite(extra)])
        d = d[(d.reference == "equivalent") & d.m.isin(DD_METHODS_ORDER)]
        s = _summary(d).reindex([m for m in DD_METHODS_ORDER if m in set(d.m)])
        s.insert(0, "suite", name)
        rows.append(s.reset_index())
    print(md(pd.concat(rows)))
    t = _suite("e6_transfer.jsonl")
    t = t[(t.reference == "equivalent") & (t.result_status == "EQ")]
    print("\nTransfer: mean / max peak per compilation (solved runs)\n")
    piv = t.pivot_table(index="mutation", columns="m", values="peak_retained_dd_nodes",
                        aggfunc=lambda s: f"{s.mean():.1f} / {s.max():.0f}")
    print(md(piv[[c for c in DD_METHODS_ORDER if c in piv.columns]].reset_index()))


def report_main():
    d = _suite("e1_mqtbench.jsonl")
    s = _suite("e1_mqtbench.jsonl", prep="sound")
    q = _suite("e3_qcec_mqtbench.jsonl")
    eq = d.reference == "equivalent"
    rows = []
    for fam, g in d[eq].groupby("family"):
        def cell(m, frame=g):
            x = frame[(frame.m == m) & (frame.result_status == "EQ")]
            return f"{x.peak_retained_dd_nodes.mean():.1f} / {x.peak_retained_dd_nodes.max():.0f}"
        gs = s[(s.family == fam) & (s.reference == "equivalent")]
        cluster = gs[gs.m == "greedy_peek"].fully_verified_by_prep
        qd = q[(q.family == fam) & (q.method == "mqtqcec_default") & (q.reference == "equivalent")]
        rows.append({"family": fam, "pairs": g.pair_id.nunique(),
                     "Cluster solves": f"{int(cluster.sum())}/{len(cluster)}",
                     "Peaq": cell("Peaq"), "Peaq+Cluster": cell("Peaq", gs),
                     "greedy_peek": cell("greedy_peek"), "lookahead": cell("qcec_lookahead"),
                     "proportional": cell("qcec_proportional"), "naive": cell("qcec_naive"),
                     "Peaq ms": round(1000 * g[g.m == "Peaq"].time_total_s.mean(), 1),
                     "QCEC default ms": round(1000 * qd.time_total_s.mean(), 1)})
    print("\n### Corrected Table 1: 156 equivalent MQT Bench pairs, mean / max peak over solved runs\n")
    print(md(pd.DataFrame(rows)))
    print("\nUnsolved runs (of 156 per method; Peaq of 780):",
          {m: int(((x.result_status != "EQ")).sum()) for m, x in d[eq].groupby("m")})


def report_qcec():
    print("\n### MQT QCEC vs Peaq (no Cluster): decided / correct / time\n")
    rows = []
    for name, qf, pf in (("MQT Bench", "e3_qcec_mqtbench.jsonl", "e1_mqtbench.jsonl"),
                         ("mutants", "e3_qcec_mutants.jsonl", "e2_mutants.jsonl"),
                         ("random", "e1_random.jsonl", "e1_random.jsonl"),
                         ("21-30 qubits", "e1_extrap.jsonl", "e1_extrap.jsonl")):
        q, p = _suite(qf), _suite(pf)
        d = pd.concat([q[q.method.str.startswith("mqtqcec")], p[p.m.isin(["Peaq", "greedy_peek"])]])
        d = d.drop_duplicates(["pair_id", "method", "prep"])
        for m, g in d.groupby("m"):
            rows.append({"suite": name, "method": m, "runs": len(g),
                         "decided": int(g.result_status.isin(["EQ", "NEQ"]).sum()),
                         "incorrect": int((g.is_correct == False).sum()),  # noqa: E712
                         "probably_*": int(g.result_status.str.startswith("PROBABLY").sum()),
                         "error/crash": int((g.result_status == "ERROR").sum()),
                         "median ms": round(1000 * g.time_total_s.median(), 1),
                         "mean ms": round(1000 * g.time_total_s.mean(), 1)})
    print(md(pd.DataFrame(rows)))


def report_mutants():
    print("\n### Non-equivalent mutants (95 pairs): outcome per method\n")
    rows = []
    for prep in ("none", "sound"):
        d = _suite("e2_mutants.jsonl", prep=prep)
        d = pd.concat([d, _suite("e4_beam_mutants.jsonl", prep=prep)]) if prep == "none" else d
        for m, g in d.groupby("m"):
            n = len(g)
            rows.append({"Cluster": prep, "method": m, "runs": n,
                         "correct NEQ %": round(100 * (g.result_status == "NEQ").mean(), 1),
                         "node cap %": round(100 * (g.result_status == "INCONCLUSIVE_NODES").mean(), 1),
                         "timeout %": round(100 * g.result_status.isin(["INCONCLUSIVE_TIME", "INCONCLUSIVE_STEPS"]).mean(), 1),
                         "false EQ": int(((g.result_status == "EQ") & (g.reference == "not_equivalent")).sum())})
    print(md(pd.DataFrame(rows)))
    d = _suite("e2_mutants.jsonl")
    to = d[(d.m == "Peaq") & (d.result_status == "INCONCLUSIVE_TIME")]
    if len(to):
        print(f"\nPeaq timeouts ({len(to)} runs): DD nodes at kill median {to.nodes_at_kill.median():.0f}, "
              f"min {to.nodes_at_kill.min():.0f}; policy share of time "
              f"{100 * (to.time_policy_s / (to.time_policy_s + to.time_env_s)).median():.0f}% (median)")
    q = _suite("e3_qcec_mutants.jsonl")
    sim = q[q.method == "mqtqcec_sim"].drop_duplicates("pair_id")
    if len(sim):
        sim_neq = set(sim[sim.result_status == "NEQ"].pair_id)
        peaq = d[d.m == "Peaq"]
        hybrid = (peaq.pair_id.isin(sim_neq) | (peaq.result_status == "NEQ")).mean()
        rest = peaq[~peaq.pair_id.isin(sim_neq)]
        print(f"Hybrid (QCEC simulation checker first, Peaq only if it finds no counterexample): "
              f"{100 * hybrid:.1f}% of Peaq runs decided vs {100 * (peaq.result_status == 'NEQ').mean():.1f}% "
              f"for Peaq alone; simulation decides {len(sim_neq)}/{sim.pair_id.nunique()} pairs "
              f"(median {1000 * sim.time_total_s.median():.0f} ms); on the other {rest.pair_id.nunique()} pairs "
              f"Peaq decides {int((rest.result_status == 'NEQ').sum())}/{len(rest)} runs")


def report_cluster():
    d = _read("e8_cluster_sweep.jsonl")
    s = _read("e1_mqtbench.jsonl")
    d = pd.concat([d, s[s.prep.isin(["sound", "original"])]])
    d = d[d.method == "greedy_peek"]
    eq = d.reference == "equivalent"
    rows = []
    for prep, g in d.groupby("prep"):
        ge = g[g.reference == "equivalent"]
        rows.append({"Cluster setting": prep, "solved analytically (eq)": f"{int(ge.fully_verified_by_prep.sum())}/{len(ge)}",
                     "false certificates (non-eq)": int(g[g.reference == "not_equivalent"].fully_verified_by_prep.sum()),
                     "gates removed %": round(100 * (1 - g.num_gates_reduced.sum() / g.num_gates_original.sum()), 1),
                     "prep ms (mean)": round(1000 * g.time_prep_s.mean(), 1),
                     "downstream wrong verdicts": int((g.is_correct == False).sum())})  # noqa: E712
    print("\n### Cluster bounds (one at a time; defaults k1=2 k2=3 nu=3 mu=4 = 'sound')\n")
    print(md(pd.DataFrame(rows)))


def report_truncation():
    print("\n### Frontier truncation (Peaq runs, no Cluster; training circuits had 4-20 qubits)\n")
    rows, over = [], 0
    for name, f in (("MQT Bench", "e1_mqtbench.jsonl"), ("random", "e1_random.jsonl"),
                    ("21-30 qubits", "e1_extrap.jsonl"), ("transfer", "e6_transfer.jsonl")):
        d = _suite(f)
        d = d[d.m == "Peaq"]
        front = d[["max_frontier_left", "max_frontier_right"]].max(axis=1)
        over += int((front > d.num_qubits).sum())
        for _, g in d.groupby(d.num_qubits > 20):
            rows.append({"suite": name, "qubits": f"{g.num_qubits.min()}-{g.num_qubits.max()}", "runs": len(g),
                         "steps with a frontier > W=20 (%)": round(100 * g.truncation_steps.sum() / g.steps.sum(), 2),
                         "runs with any truncation": int((g.truncation_steps > 0).sum()),
                         "steps with a frontier > K=4 (%)": round(100 * g.peek_truncation_steps.sum() / g.steps.sum(), 1),
                         "max frontier": int(front[g.index].max())})
    print(md(pd.DataFrame(rows)))
    print(f"\nRuns whose frontier exceeded the circuit's qubit count: {over} "
          "(a frontier holds at most one gate per qubit, so W=20 cannot truncate up to 20 qubits)")

    print("\nRetrained with another W (E11, final checkpoints, 5 seeds, equivalent pairs; W=20 is the control)\n")
    d = _e11_runs()
    d = d[(d.tag == "final") & d.config.isin(["T2_W10_K4", "T0_control", "T2_W40_K4"])
          & (d.reference == "equivalent")]
    rows = []
    for (suite, w), g in d.groupby(["suite", "W"]):
        rows.append({"suite": {"mqtbench": "MQT Bench (156)", "random": "random (969)"}[suite], "W": int(w),
                     "runs": len(g),
                     "steps with a frontier > W (%)": 100 * g.truncation_steps.sum() / g.steps.sum(),
                     "runs with any truncation": int((g.truncation_steps > 0).sum()),
                     "solved": f"{int(g.solved.sum())}/{len(g)}",
                     "mean peak": g[g.solved].groupby("seed").peak_retained_dd_nodes.mean().mean()})
    print(md(pd.DataFrame(rows), 2))


def report_memory():
    print("\n### Memory: largest DD on the chosen path vs largest DD ever built (incl. peeks), equivalent pairs\n")
    rows = []
    for name, f in (("MQT Bench", "e1_mqtbench.jsonl"), ("random", "e1_random.jsonl"),
                    ("21-30 qubits", "e1_extrap.jsonl")):
        d = _suite(f)
        d = d[(d.reference == "equivalent") & (d.result_status == "EQ") & d.m.isin(["Peaq", "greedy_peek", "qcec_lookahead"])]
        for m, g in d.groupby("m"):
            rows.append({"suite": name, "method": m, "mean retained": round(g.peak_retained_dd_nodes.mean(), 1),
                         "max retained": int(g.peak_retained_dd_nodes.max()),
                         "mean peek": round(g.peak_peek_dd_nodes.mean(), 1), "max peek": int(g.peak_peek_dd_nodes.max()),
                         "runs where peek > retained": int((g.peak_peek_dd_nodes > g.peak_retained_dd_nodes).sum())})
    print(md(pd.DataFrame(rows)))


def report_exact():
    ex = _read("e9_exact.jsonl")
    opt = ex[(ex.method == "exact_opt") & (ex.result_status == "EQ") & (ex.suite == "mqtbench")]
    opt = opt.set_index("pair_id").peak_retained_dd_nodes
    d = pd.concat([_suite("e1_mqtbench.jsonl"), _suite("e4_beam_mqtbench.jsonl")])
    d = d[(d.result_status == "EQ") & d.pair_id.isin(opt.index)].copy()
    d["gap"] = d.peak_retained_dd_nodes - d.pair_id.map(opt)
    g = d.groupby("m").agg(runs=("gap", "size"), optimal_pct=("gap", lambda s: 100 * (s == 0).mean()),
                           mean_gap=("gap", "mean"), max_gap=("gap", "max"))
    n_try = ex[(ex.method == "exact_opt") & (ex.suite == "mqtbench")].pair_id.nunique()
    print(f"\n### Optimality gap: exact minimum peak on {len(opt)} of {n_try} MQT Bench pairs (<= 5 qubits)\n")
    print(md(g.reindex([m for m in DD_METHODS_ORDER + ["beam_b2"] if m in g.index]).reset_index(), 2))


def report_permuted():
    p = pd.read_csv(os.path.join(R, "permuted_pairs.csv"))
    print("\n### The 29 non-equivalent MQT Bench pairs (exact check up to 11 qubits)\n")
    rows = []
    for fam, g in p.groupby("family"):
        rows.append({"family": fam, "checked": len(g),
                     "compiled = bit-reversal x alg": int(g.get("output_permutation", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
                     "compiled = CZ product x alg (other graph)": int(g.get("diagonal_is_z_cz", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())})
    print(md(pd.DataFrame(rows)))


def report_tolerant():
    d = _read("recheck_tolerant.jsonl")
    s = _read("soundness_tolerant.jsonl")
    if len(d):
        print("\n### Tolerant identity check (1 - |Tr|/2^n <= 1e-8): re-check of runs that said NEQ on equivalent pairs\n")
        print(md(d.groupby(["pair_id"]).result_status.value_counts().unstack(fill_value=0).reset_index()))
    if len(s):
        print("\nSoundness of the tolerant check on non-equivalent pairs: false EQ =",
              int(((s.result_status == "EQ") & (s.reference == "not_equivalent")).sum()), "of", len(s), "runs")


def _eq_cell(g):
    """'EQ/N | median ms' for one method on equivalent pairs."""
    if not len(g):
        return ""
    return f"{int((g.result_status == 'EQ').sum())}/{len(g)}; {1000 * g.time_total_s.median():.0f} ms"


def _peak_cell(g):
    x = g[g.result_status == "EQ"]
    if not len(g):
        return ""
    return f"{int(len(x))}/{len(g)}; {x.peak_retained_dd_nodes.mean():.1f} / {x.peak_retained_dd_nodes.max():.0f}"


def report_qcec_zx():
    """Advisor's request: MQT QCEC with the ZX checker on and off, against Peaq."""
    d = pd.concat([_suite("e1_mqtbench.jsonl"), _suite("e3_qcec_mqtbench.jsonl")])
    d = d[d.reference == "equivalent"].drop_duplicates(["pair_id", "method"])
    rows = []
    for fam, g in d.groupby("family"):
        rows.append({"family": fam, "pairs": g.pair_id.nunique(),
                     "QCEC ZX on (default)": _eq_cell(g[g.method == "mqtqcec_default"]),
                     "QCEC ZX off (default w/o ZX)": _eq_cell(g[g.method == "mqtqcec_default_nozx"]),
                     "QCEC DD only": _eq_cell(g[g.method == "mqtqcec_alt_proportional"]),
                     "QCEC DD scheme, our backend": _peak_cell(g[g.method == "qcec_proportional_dyn"]),
                     "Peaq (5 seeds)": _peak_cell(g[g.m == "Peaq"]),
                     "Peaq ms": round(1000 * g[g.m == "Peaq"].time_total_s.median()),
                     "manuscript proportional": _peak_cell(g[g.method == "qcec_proportional"])})
    print("\n### MQT QCEC with ZX on / off vs Peaq: 156 equivalent MQT Bench pairs\n")
    print("QCEC columns: verified/N; median time. DD columns: verified/N; mean / max peak DD nodes "
          "(QCEC does not report DD sizes, so its proportional scheme is also run in our backend).\n")
    print(md(pd.DataFrame(rows)))


def report_arch(dd_file="e6_arch.jsonl", qcec_file="e3_qcec_arch.jsonl", label="architecture",
                title="Frozen models on other architectures (native gate set + connectivity, Qiskit O3)"):
    d = pd.concat([_suite(dd_file), _suite(qcec_file)]) if glob.glob(os.path.join(R, dd_file)) else None
    if d is None or not len(d):
        return
    d = d[d.reference == "equivalent"]
    rows = []
    for cfg, g in d.groupby("mutation"):
        rows.append({label: cfg, "pairs": g.pair_id.nunique(),
                     "Peaq (5 seeds)": _peak_cell(g[g.m == "Peaq"]),
                     "greedy_peek": _peak_cell(g[g.m == "greedy_peek"]),
                     "QCEC scheme (port)": _peak_cell(g[g.m == "qcec_proportional_dyn"]),
                     "lookahead": _peak_cell(g[g.m == "qcec_lookahead"]),
                     "naive": _peak_cell(g[g.m == "qcec_naive"]),
                     "QCEC ZX on": _eq_cell(g[g.method == "mqtqcec_default"]),
                     "QCEC ZX off": _eq_cell(g[g.method == "mqtqcec_default_nozx"])})
    print(f"\n### {title}\n")
    print("DD columns: verified/N; mean / max peak DD nodes. QCEC columns: verified/N; median time. "
          "Identity test with tolerance 1e-8 as in QCEC.\n")
    print(md(pd.DataFrame(rows)))

    # Peaks above are over each method's own solved runs; compare on pairs every scheduler solves.
    dd = ["Peaq", "greedy_peek", "qcec_proportional_dyn", "qcec_lookahead"]
    x = d[d.m.isin(dd)]
    solved_by_all = x.assign(s=x.result_status == "EQ").groupby("pair_id").s.all()
    common = x[x.pair_id.isin(solved_by_all[solved_by_all].index)]
    piv = common.groupby(["mutation", "m"]).peak_retained_dd_nodes.agg(
        lambda s: f"{s.median():.0f} / {s.mean():.0f} / {s.max():.0f}").unstack("m")[dd]
    print(f"\nOnly the {common.pair_id.nunique()} pairs solved by every DD scheduler "
          f"(every Peaq seed included): median / mean / max peak DD nodes\n")
    print(md(piv.reset_index().rename(columns={"mutation": "architecture",
                                               "qcec_proportional_dyn": "QCEC scheme (port)"})))
    f = d[d.result_status != "EQ"].reset_index(drop=True)
    runs = d.groupby("m").size()
    fail = pd.crosstab(f.m, f.result_status)
    fail.insert(0, "runs", runs.reindex(fail.index))
    fail.insert(1, "failed %", (100 * fail.drop(columns="runs").sum(axis=1) / fail.runs).round(1))
    print("\nWhy runs fail (QCEC: no node cap; DD schedulers: 2e4-node cap, 60 s)\n")
    print(md(fail.reset_index().rename(columns={"m": "method"})))


def report_tket():
    report_arch("e6_tket.jsonl", "e3_qcec_tket.jsonl", label="TKET strategy",
                title="Frozen models on circuits compiled by a second compiler (TKET, {Rz, SX, X, CX})")


def report_scale():
    """Widths beyond the paper: per family and width, verified runs and peaks / times."""
    if not glob.glob(os.path.join(R, "e7_scale.jsonl")):
        return
    d = pd.concat([_suite("e7_scale.jsonl")] +
                  ([_suite("e3_qcec_scale.jsonl")] if glob.glob(os.path.join(R, "e3_qcec_scale.jsonl")) else []))
    rows = []
    for (fam, n), g in d.groupby(["family", "num_qubits"]):
        row = {"family": fam, "qubits": n,
               "Peaq (5 seeds)": _peak_cell(g[g.m == "Peaq"]),
               "greedy_peek": _peak_cell(g[g.m == "greedy_peek"]),
               "QCEC scheme (port)": _peak_cell(g[g.m == "qcec_proportional_dyn"]),
               "lookahead": _peak_cell(g[g.m == "qcec_lookahead"])}
        for m, col in (("mqtqcec_default", "QCEC ZX on"), ("mqtqcec_default_nozx", "QCEC ZX off"),
                       ("mqtqcec_alt_proportional", "QCEC DD only"),
                       ("mqtqcec_alt_proportional_noopt", "QCEC DD, no preproc.")):
            row[col] = _eq_cell(g[g.method == m])
        row["Peaq median s"] = round(g[g.m == "Peaq"].time_total_s.median(), 1)
        rows.append(row)
    print("\n### Beyond the paper's widths: 32-64 qubits (MQT Bench generator, Qiskit O3), 300 s limit\n")
    print("DD columns: verified/N; mean / max peak DD nodes. QCEC columns: verified/N; median time.\n")
    print(md(pd.DataFrame(rows)))


REPORTS = {"e11": report_e11, "main": report_main, "qcec_zx": report_qcec_zx, "arch": report_arch,
           "tket": report_tket, "scale": report_scale,
           "learning": report_learning, "qcec": report_qcec,
           "mutants": report_mutants, "cluster": report_cluster, "truncation": report_truncation,
           "memory": report_memory, "exact": report_exact, "permuted": report_permuted,
           "tolerant": report_tolerant}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in REPORTS.items():
        if which in (name, "all"):
            fn()
