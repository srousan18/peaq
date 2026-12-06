#!/bin/bash
# Submit queue workers. Run from the repo root on the login node.
#
#   cluster/submit.sh QUEUE SLOT_CPUS PARTITION:N [PARTITION:N ...]
#
# Default: N whole-node jobs per partition (--exclusive --mem=0); each runs
# floor(node CPUs / SLOT_CPUS) tasks at once. SINGLE=1 instead submits N one-slot jobs
# (--cpus-per-task=SLOT_CPUS --mem=$MEM), for long tasks that should not hold a node.
#
#   cluster/submit.sh train 5 genoa:5 turin:5 rome:3                 # 147 training slots
#   SINGLE=1 TIME=96:00:00 cluster/submit.sh train_long 5 rome:10     # 10 long runs
#   cluster/submit.sh e11 1 naples:8 dhabi:7                         # 1-CPU eval tasks
#
# Env: TIME (default 24:00:00), MEM (SINGLE mode, default 16G), CLAIM_UNTIL_H, VENV,
#      LOG_ROOT (default ~/logs_qcec; SLURM logs go to $LOG_ROOT/slurm/q_<queue>.<jobid>.out).
set -euo pipefail

QUEUE=${1:?queue name}; SLOT_CPUS=${2:?cpus per task}; shift 2
TIME=${TIME:-24:00:00}
MEM=${MEM:-16G}
LOG_ROOT=${LOG_ROOT:-$HOME/logs_qcec}
cd "$(dirname "$0")/.."
[[ -f "cluster/tasks/$QUEUE.tsv" ]] || { echo "missing cluster/tasks/$QUEUE.tsv"; exit 1; }
mkdir -p "$LOG_ROOT/slurm"

export_vars="ALL,QUEUE=$QUEUE,SLOT_CPUS=$SLOT_CPUS,REPO=$PWD,LOG_ROOT=$LOG_ROOT"
[[ -n "${VENV:-}" ]] && export_vars+=",VENV=$VENV"
[[ -n "${CLAIM_UNTIL_H:-}" ]] && export_vars+=",CLAIM_UNTIL_H=$CLAIM_UNTIL_H"

for spec in "$@"; do
    part=${spec%%:*}; n=${spec##*:}
    if [[ "${SINGLE:-0}" == 1 ]]; then
        res=(--cpus-per-task="$SLOT_CPUS" --mem="$MEM")
    else
        res=(--exclusive --mem=0)
    fi
    for (( k = 0; k < n; k++ )); do
        sbatch --partition="$part" --time="$TIME" --job-name="q_$QUEUE" "${res[@]}" \
               --output="$LOG_ROOT/slurm/%x.%j.out" --error="$LOG_ROOT/slurm/%x.%j.err" \
               --export="$export_vars" cluster/run_queue.sbatch
    done
done
