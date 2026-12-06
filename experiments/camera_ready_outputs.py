"""
experiments/camera_ready_outputs.py
===================================
Figures and LaTeX tables for the AAAI-27 camera-ready version, generated from the
rebuttal harness results in results/rebuttal/.

  .venv/bin/python experiments/camera_ready_outputs.py [OUTDIR]

Conventions (as in rebuttal_tables.py, plus):
  - every DD run is scored with the tolerant identity check (1 - |Tr|/2^n <= 1e-8):
    strict-check runs that said NEQ on equivalent pairs are replaced by their rerun in
    recheck_tolerant.jsonl;
  - naive / proportional / lookahead apply each circuit's gates in circuit order (lin_*);
    "Proportional" is MQT QCEC's proportional scheme on those streams (lin_proportional_dyn);
  - Cluster is the sound rule (prep == "sound");
  - peaks are averaged over solved runs, times over all runs; Peaq aggregates all 5 seeds;
  - Peaq on the random pairs uses the re-timed runs of e12_timing_random.jsonl (see RETIMED).
"""

import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rebuttal_tables import R, _label, _read, _with_certified_references  # noqa: E402

KEY = ["suite", "pair_id", "method", "prep"]
_RECHECK = pd.read_json(os.path.join(R, "recheck_tolerant.jsonl"), lines=True).set_index(KEY)


def tolerant(d):
    """Overlay the tolerant identity recheck onto strict-identity runs."""
    d = d.copy()
    idx = d.set_index(KEY).index
    hit = idx.isin(_RECHECK.index)
    for c in ["result_status", "peak_retained_dd_nodes", "time_total_s"]:
        d.loc[hit, c] = _RECHECK.loc[idx[hit], c].values
    return d


# Peaq on the random pairs was re-timed on 2026-12-02 (e12_timing_random.jsonl): the October
# run in e1_random.jsonl was about 2x slower than the same code runs; peaks are identical.
RETIMED = {"e1_random.jsonl": "e12_timing_random.jsonl"}
RETIME_KEY = ["pair_id", "method", "prep"]


def load(pattern, prep="none"):
    """Runs of `pattern` plus the circuit-order fixed schemes of the same suite (e10_lin_*);
    re-timed runs (RETIMED, tolerant identity test already) replace their originals."""
    lin = "e10_lin_" + pattern.split("_", 1)[1]
    d = tolerant(pd.concat([_read(pattern), _read(lin)], ignore_index=True))
    new = _read(RETIMED[pattern]) if pattern in RETIMED else pd.DataFrame()
    if len(new):
        replaced = d.set_index(RETIME_KEY).index.isin(new.set_index(RETIME_KEY).index)
        d = pd.concat([d[~replaced], new], ignore_index=True)
    d = _with_certified_references(d)
    d = d[d.prep == prep].copy()
    d["m"] = d.method.map(_label)
    d["solved"] = d.result_status == "EQ"
    return d


def load_qcec(pattern):
    q = _with_certified_references(_read(pattern))
    q["solved"] = q.result_status == "EQ"
    return q


# ── formatting ────────────────────────────────────────────────────────────────

def num(v):
    if pd.isna(v):
        return "--"
    if v >= 1000:
        return f"{v / 1000:.1f}k"
    return f"{v:.1f}" if v < 10 else f"{v:.0f}"


def ms(v):
    return f"{v / 1000:.1f}\\,s" if v >= 1000 else f"{v:.0f}\\,ms"


def pct(v):
    return f"{100 * v:.1f}\\%"


def pc(v):
    """percentage without the sign (unit in the header); 100 without decimals"""
    return "100" if round(1000 * v) == 1000 else f"{100 * v:.1f}"


# ── Table 1: equivalent MQT Bench pairs ───────────────────────────────────────

FAMILIES = [("dj", "DJ"), ("ghz", "GHZ"), ("bv", "BV"), ("wstate", "W-State"), ("qnn", "QNN"),
            ("graphstate", "GraphState"), ("qaoa", "QAOA"), ("qftentangled", "QFT-Ent."),
            ("vqe_su2", "VQE-SU2"), ("vqe_real_amp", "VQE-RealAmp")]
BASELINES = ["greedy_peek", "lin_naive", "lin_proportional_dyn", "lin_lookahead"]


def table1():
    d = load("e1_mqtbench.jsonl")
    s = load("e1_mqtbench.jsonl", "sound")
    q = load_qcec("e3_qcec_mqtbench.jsonl")
    d, s = d[d.reference == "equivalent"], s[s.reference == "equivalent"]
    q = q[(q.reference == "equivalent") & (q.method == "mqtqcec_default")]

    def peak(x):
        return x[x.solved].peak_retained_dd_nodes.mean()

    def best(vals):
        b = min(v for v in vals if not pd.isna(v))
        return [f"\\textbf{{{num(v)}}}" if num(v) == num(b) else num(v) for v in vals]

    lines = []
    for fam, name in FAMILIES + [(None, "\\textbf{All}")]:
        g = d if fam is None else d[d.family == fam]
        gs = s if fam is None else s[s.family == fam]
        gq = q if fam is None else q[q.family == fam]
        cl = gs[gs.m == "greedy_peek"].fully_verified_by_prep
        p, pc = g[g.m == "Peaq"], gs[gs.m == "Peaq"]
        built = pc[pc.solved & pc.dd_built.astype(bool)]
        pc_peak = "none$^*$" if built.empty else num(built.peak_retained_dd_nodes.mean())
        peaks = best([peak(p)] + [peak(g[g.m == m]) for m in BASELINES])
        if fam is None:
            lines.append("    \\midrule")
        lines.append(" & ".join([name, str(g.pair_id.nunique()), f"{int(cl.sum())}/{len(cl)}",
                                 peaks[0], ms(1000 * p.time_total_s.mean()),
                                 pc_peak, ms(1000 * pc.time_total_s.mean()), ""] + peaks[1:]
                                + [ms(1000 * gq.time_total_s.mean())]) + " \\\\")
    # worst case and verified counts
    allp = [d[d.m == "Peaq"]] + [d[d.m == m] for m in BASELINES]
    mx = [num(round(x[x.solved].peak_retained_dd_nodes.max())) if x.solved.any() else "--" for x in allp]
    mx = [v.replace(".0", "") if "k" not in v else v for v in mx]
    pc = s[s.m == "Peaq"]
    pcmax = str(int(pc[pc.solved & pc.dd_built.astype(bool)].peak_retained_dd_nodes.max()))
    lines.append(" & ".join(["Max", "", "", mx[0], "", pcmax, "", ""] + mx[1:] + [""]) + " \\\\")
    ver = [f"{x.solved.sum()}/{len(x)}" for x in allp]
    lines.append(" & ".join(["Verified", "", "", ver[0], "", f"{pc.solved.sum()}/{len(pc)}", "", ""]
                            + ver[1:] + [f"{q.solved.sum()}/{len(q)}"]) + " \\\\")
    return "\n".join(lines)


# ── distribution-shift table ──────────────────────────────────────────────────

SHIFTS = [
    ("Qiskit O0--O3", "e6_transfer.jsonl", "e3_qcec_transfer.jsonl", ["opt0", "opt1", "opt2", "opt3"]),
    ("Gate sets (3)", "e6_transfer.jsonl", "e3_qcec_transfer.jsonl", ["cz", "rxrzcz", "rzz"]),
    ("Devices (7)", "e6_arch.jsonl", "e3_qcec_arch.jsonl", None),
    ("TKET", "e6_tket.jsonl", "e3_qcec_tket.jsonl", None),
]
DD_COMMON = ["Peaq", "greedy_peek", "lin_proportional_dyn", "lin_lookahead"]


def shift_table():
    lines, report = [], []
    for name, ddf, qf, muts in SHIFTS:
        d, q = load(ddf), load_qcec(qf)
        if muts:
            d, q = d[d.mutation.isin(muts)], q[q.mutation.isin(muts)]
        d, q = d[d.reference == "equivalent"], q[q.reference == "equivalent"]
        ok = d[d.m.isin(DD_COMMON)].groupby("pair_id").solved.all()
        common = ok[ok].index
        mean = {m: d[(d.m == m) & d.pair_id.isin(common)].peak_retained_dd_nodes.mean() for m in DD_COMMON}
        ver = {m: d[d.m == m].solved.mean() for m in ["Peaq", "greedy_peek", "lin_proportional_dyn"]}
        qv = {m: q[q.method == m].solved.mean() for m in ["mqtqcec_default_nozx", "mqtqcec_default"]}
        lines.append(" & ".join([name, str(d.pair_id.nunique()), pc(ver["Peaq"]), pc(qv["mqtqcec_default_nozx"]),
                                 pc(qv["mqtqcec_default"]), num(mean["Peaq"]), num(mean["greedy_peek"]),
                                 num(mean["lin_proportional_dyn"])]) + " \\\\")
        report.append(f"{name}: common pairs {len(common)}; lookahead mean {mean['lin_lookahead']:.1f}; "
                      f"QCEC DD-only {q[q.method == 'mqtqcec_alt_proportional'].solved.mean():.3f}")
    return "\n".join(lines), report


# ── figures ───────────────────────────────────────────────────────────────────

BASE = 11
plt.rcParams.update({"font.family": "serif", "font.size": BASE, "axes.labelsize": BASE,
                     "legend.fontsize": BASE - 1.5, "xtick.labelsize": BASE - 1,
                     "ytick.labelsize": BASE - 1, "figure.dpi": 150})
STYLE = {  # key: (label, color, linestyle, marker)
    "Peaq": ("Peaq (5 seeds)", "#1565C0", "-", "o"),
    "Peaq+Cluster": ("Peaq & Cluster", "#42A5F5", "--", "D"),
    "lin_naive": ("Naive", "#F44336", ":", "s"),
    "lin_proportional_dyn": ("Proportional", "#FF9800", "-.", "^"),
    "lin_lookahead": ("Lookahead", "#4CAF50", (0, (5, 1)), "v"),
}


def _line(ax, x, y, key):
    label, c, ls, mk = STYLE[key]
    ax.semilogy(x, y, color=c, ls=ls, marker=mk, ms=4, lw=2.0 if key == "Peaq" else 1.6, label=label)


def _handles(keys):
    return [mlines.Line2D([], [], color=STYLE[k][1], ls=STYLE[k][2], marker=STYLE[k][3], ms=4,
                          lw=2.0 if k == "Peaq" else 1.6, label=STYLE[k][0]) for k in keys]


def fig_random(outdir):
    d, s = load("e1_random.jsonl"), load("e1_random.jsonl", "sound")
    frames = {k: d[d.m == k] for k in ["Peaq", "lin_naive", "lin_proportional_dyn", "lin_lookahead"]}
    frames["Peaq+Cluster"] = s[s.m == "Peaq"]
    keys = ["Peaq", "Peaq+Cluster", "lin_naive", "lin_proportional_dyn", "lin_lookahead"]
    for col, ylabel, fname, solved_only in (
            ("peak_retained_dd_nodes", "Mean peak DD nodes", "cr_random_peak_dd.png", True),
            ("time_total_s", "Mean wall-clock time (s)", "cr_random_walltime.png", False)):
        fig, ax = plt.subplots(figsize=(4.74, 3.5))
        for k in keys:
            x = frames[k]
            x = x[x.solved] if solved_only else x
            g = x.groupby("num_qubits")[col].mean()
            _line(ax, g.index, g.values, k)
        ax.set_xlabel("Qubits")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", ls="--", lw=0.35, alpha=0.5)
        if solved_only:
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:.1g}"))
        fig.legend(handles=_handles(keys), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.01))
        fig.tight_layout(rect=(0, 0.16, 1, 1))
        fig.savefig(os.path.join(outdir, fname), dpi=300)
        plt.close(fig)


def fig_qaoa(outdir):
    d = pd.concat([load("e1_mqtbench.jsonl"), load("e1_extrap.jsonl")])
    d = d[(d.family == "qaoa") & (d.reference == "equivalent")]
    keys = ["Peaq", "lin_naive", "lin_proportional_dyn", "lin_lookahead"]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for k in keys:
        x = d[d.m == k]
        ok = x[x.solved].groupby("num_qubits").peak_retained_dd_nodes.mean()
        _line(ax, ok.index, ok.values, k)
        if k != "Peaq":
            bad = x[~x.solved]
            ax.scatter(bad.num_qubits, bad.peak_retained_dd_nodes, marker="x", s=60, lw=2.5,
                       color=STYLE[k][1], zorder=5)
    ax.axvline(20.5, color="gray", ls="--", lw=1)
    ax.axvspan(20.5, 30.5, color="0.93", zorder=0)
    ax.set_xlim(1.5, 30.5)
    ax.set_xticks([2, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("Qubits")
    ax.set_ylabel("Peak DD nodes (log)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:.1g}"))
    ax.grid(True, which="both", ls="--", lw=0.35, alpha=0.5)
    fail = mlines.Line2D([], [], color="gray", marker="x", ls="", ms=8, mew=2.5, label="failed / timeout")
    fig.legend(handles=_handles(keys) + [fail], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(os.path.join(outdir, "cr_qaoa_2to30.png"), dpi=300)
    plt.close(fig)


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "camera_ready")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "tab_main_rows.tex"), "w") as f:
        f.write(table1() + "\n")
    rows, report = shift_table()
    with open(os.path.join(outdir, "tab_shift_rows.tex"), "w") as f:
        f.write(rows + "\n")
    fig_random(outdir)
    fig_qaoa(outdir)
    print("\n".join(report))
    print(f"wrote tables and figures to {outdir}")


if __name__ == "__main__":
    main()
