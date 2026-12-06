#!/bin/zsh
# Re-time Peaq (5 seeds) on the 969 random pairs, with and without Cluster (sound).
# The October run (e1_random.jsonl, 2026-10-24 23:40) was ~2x slower than the same code
# runs now; peaks are deterministic and are checked against it.
cd "$(dirname "$0")/../.."
.venv/bin/python experiments/rebuttal_eval.py --suite random \
  --methods rl_s1525 rl_s2024 rl_s314 rl_s7777 rl_s9999 --prep none sound \
  --identity-tolerance 1e-8 --out results/rebuttal/e12_timing_random.jsonl
echo ALL_DONE
