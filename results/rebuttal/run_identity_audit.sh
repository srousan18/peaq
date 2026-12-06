#!/bin/zsh
# Identity audit: rerun every EQ verdict obtained with the tolerant identity test
# (1 - |Tr D|/2^n <= 1e-8) and record identity_strict / identity_gap (e13_audit_*.jsonl).
# Verdict audit only; timings stay from the original runs.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
R=results/rebuttal
T=(--identity-tolerance 1e-8)
L=(lin_naive lin_proportional lin_proportional_dyn lin_lookahead)
F=(greedy_peek qcec_lookahead qcec_naive qcec_proportional qcec_proportional_dyn rl_s1525 rl_s2024 rl_s314 rl_s7777 rl_s9999)
S=(greedy_peek qcec_lookahead qcec_proportional_dyn rl_s1525 rl_s2024 rl_s314 rl_s7777 rl_s9999)
RL=(rl_s1525 rl_s2024 rl_s314 rl_s7777 rl_s9999)
audit() { $PY experiments/rebuttal_eval.py "$@" $T; }
case $1 in
  lin)
    for s in mqtbench random extrap transfer tket arch; do
      audit --suite $s --methods $L --prep none sound --rerun-eq $R/e10_lin_$s.jsonl --out $R/e13_audit_lin_$s.jsonl
    done
    audit --suite scale --methods $L --prep none --timeout 300 --rerun-eq $R/e10_lin_scale.jsonl --out $R/e13_audit_lin_scale.jsonl ;;
  peaq)
    audit --suite random --methods $RL --prep none sound --rerun-eq $R/e12_timing_random.jsonl --out $R/e13_audit_e12_random.jsonl
    audit --suite scale --methods $S --prep none --timeout 300 --rerun-eq $R/e7_scale.jsonl --out $R/e13_audit_e7_scale.jsonl ;;
  shift)
    audit --suite arch --methods $F --prep none --rerun-eq $R/e6_arch.jsonl --out $R/e13_audit_e6_arch.jsonl
    audit --suite tket --methods $F --prep none --rerun-eq $R/e6_tket.jsonl --out $R/e13_audit_e6_tket.jsonl ;;
  recheck)  # strict-test runs rescued by the tolerance (recheck_tolerant.jsonl); beam_b4 and MQT QCEC rows not audited
    K=$R/recheck_tolerant.jsonl
    audit --suite mqtbench --methods qcec_naive qcec_naive_obs --prep none sound original --rerun-eq $K --out $R/e13_audit_recheck_mqtbench.jsonl
    audit --suite random --methods $RL qcec_naive qcec_proportional qcec_proportional_dyn qcec_lookahead greedy_peek greedy_peek_match greedy_peek_k20 --prep none sound original --rerun-eq $K --out $R/e13_audit_recheck_random.jsonl
    audit --suite transfer --methods $RL greedy_peek qcec_lookahead qcec_proportional qcec_naive --prep none --rerun-eq $K --out $R/e13_audit_recheck_transfer.jsonl ;;
esac
echo DONE $1
