#!/bin/zsh
# Circuit-order fixed schemes (lin_*) on every suite; tolerant identity test (as MQT QCEC).
cd "$(dirname "$0")/../.."
M=(lin_naive lin_proportional lin_proportional_dyn lin_lookahead)
T=(--identity-tolerance 1e-8)
PY=.venv/bin/python
R=results/rebuttal
$PY experiments/rebuttal_eval.py --suite mqtbench --methods $M --prep none sound $T --out $R/e10_lin_mqtbench.jsonl
$PY experiments/rebuttal_eval.py --suite random   --methods $M --prep none sound $T --out $R/e10_lin_random.jsonl
$PY experiments/rebuttal_eval.py --suite extrap   --methods $M --prep none $T --out $R/e10_lin_extrap.jsonl
$PY experiments/rebuttal_eval.py --suite mutants  --methods $M --prep none $T --out $R/e10_lin_mutants.jsonl
$PY experiments/rebuttal_eval.py --suite transfer --methods $M --prep none $T --out $R/e10_lin_transfer.jsonl
$PY experiments/rebuttal_eval.py --suite tket     --methods $M --prep none $T --out $R/e10_lin_tket.jsonl
$PY experiments/rebuttal_eval.py --suite arch     --methods $M --prep none $T --out $R/e10_lin_arch.jsonl
$PY experiments/rebuttal_eval.py --suite scale    --methods $M --prep none $T --timeout 300 --out $R/e10_lin_scale.jsonl
echo ALL_DONE
