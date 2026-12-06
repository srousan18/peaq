"""
identity_audit_summary.py
=========================
Numbers behind the identity test in the appendix ("Protocol"): a run verifies a pair if
its final DD is the identity up to global phase (strict test), or, to absorb rounding
errors, if 1 - |Tr D|/2^n <= 1e-8 (relaxed test, MQT QCEC's threshold).

Reads the identity audit (results/rebuttal/e13_audit_*.jsonl: every EQ verdict obtained
with the relaxed test, rerun with identity_strict / identity_gap recorded; produced by
results/rebuttal/run_identity_audit.sh) and all runs that used the relaxed test on
non-equivalent pairs.

  python experiments/identity_audit_summary.py
"""
import glob
import os

import pandas as pd

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "rebuttal")


def read(pattern):
    files = sorted(glob.glob(os.path.join(R, pattern)))
    return pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)


def main():
    a = read("e13_audit_*.jsonl")
    eq = a[a.result_status == "EQ"]
    relaxed = eq[~eq.identity_strict.astype(bool)]
    print(f"audited EQ verdicts:                 {len(eq)}")
    print(f"  accepted only by the relaxed test: {len(relaxed)} runs on "
          f"{relaxed[['suite', 'pair_id']].drop_duplicates().shape[0]} pairs, "
          f"{relaxed.num_qubits.min()}-{relaxed.num_qubits.max()} qubits")
    print(f"  their max |1 - |Tr D|/2^n|:        {relaxed.identity_gap.abs().max():.1e}")
    big = eq[eq.num_qubits >= 28]
    print(f"  verdicts at >= 28 qubits:          {len(big)}, strict test passes on "
          f"{int(big.identity_strict.astype(bool).sum())}")

    files = [f for f in sorted(glob.glob(os.path.join(R, "*.jsonl")))
             if not os.path.basename(f).startswith("e13_audit_")]
    runs = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
    if "identity_tolerance" not in runs:
        runs["identity_tolerance"] = None
    neq = runs[(runs.reference == "not_equivalent") & runs.identity_tolerance.notna()]
    print(f"relaxed-test runs on non-equivalent pairs: {len(neq)}, "
          f"returned equivalent: {int((neq.result_status == 'EQ').sum())}")


if __name__ == "__main__":
    main()
