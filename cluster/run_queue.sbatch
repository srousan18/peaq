#!/bin/bash
#SBATCH --job-name=qcec_queue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#
# Worker pool that drains a task queue. Submit it through cluster/submit.sh, which adds
# the partition, time limit, log paths and either --exclusive (whole node) or --cpus-per-task.
#
# Starts floor(allocated CPUs / SLOT_CPUS) workers; each worker repeatedly claims the next
# unclaimed line of cluster/tasks/$QUEUE.tsv ("<task_id><TAB><shell command>") and runs it
# from $REPO with the venv active, pinned to its own SLOT_CPUS cores. Claims are atomic
# mkdirs on shared storage, so any number of jobs on any partitions can drain one queue.
#
# Logs and queue state live outside the repo, under LOG_ROOT (default ~/logs_qcec):
#   slurm/<job>.<id>.out|err       one per SLURM job (set by submit.sh)
#   queue/<QUEUE>/logs/<task>.log  console output of each task
#   queue/<QUEUE>/{claims,done,failed}/
# Training outputs (models, checkpoints, tensorboard, config.json) go to $REPO/runs/.
#
# Env: QUEUE (required), SLOT_CPUS (default 5 = NUM_ENVS 4 + learner), REPO, VENV, LOG_ROOT,
#      CLAIM_UNTIL_H (stop claiming new tasks this many hours after the job starts).

set -u
REPO=${REPO:-$HOME/qcec_rl_dd}
VENV=${VENV:-$HOME/venv_qcec}
QUEUE=${QUEUE:?set QUEUE=<name of cluster/tasks/NAME.tsv>}
SLOT_CPUS=${SLOT_CPUS:-5}
CLAIM_UNTIL_H=${CLAIM_UNTIL_H:-1000}
TASKS_DIR=${TASKS_DIR:-cluster/tasks}
LOG_ROOT=${LOG_ROOT:-$HOME/logs_qcec}
QUEUE_ROOT=${QUEUE_ROOT:-$LOG_ROOT/queue}

# --- kill all implicit threading: one process = one core ---
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 QISKIT_PARALLEL=FALSE RAYON_RS_NUM_CPUS=1 TORCH_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PROGRESS_BAR=0
ulimit -s unlimited

cd "$REPO" || exit 1
# shellcheck disable=SC1091
source "$VENV/bin/activate"

TASKS="$TASKS_DIR/$QUEUE.tsv"
QDIR="$QUEUE_ROOT/$QUEUE"
mkdir -p "$QDIR/claims" "$QDIR/done" "$QDIR/failed" "$QDIR/logs"
[[ -f "$TASKS" ]] || { echo "missing $TASKS"; exit 1; }

JOB=${SLURM_JOB_ID:-local}
HOST=$(hostname)
CPUS=${SLURM_CPUS_ON_NODE:-$(getconf _NPROCESSORS_ONLN)}
SLOTS=$(( CPUS / SLOT_CPUS ))
(( SLOTS < 1 )) && SLOTS=1
# CPUs this job may use (cgroup), for pinning each worker to its own cores. Empty on macOS.
CPU_LIST=$(python -c 'import os; print(" ".join(map(str, sorted(os.sched_getaffinity(0)))))' 2>/dev/null || true)
command -v taskset >/dev/null 2>&1 || CPU_LIST=""
now() { date '+%Y-%m-%dT%H:%M:%S'; }
echo "[$(now)] host=$HOST job=$JOB cpus=$CPUS slot_cpus=$SLOT_CPUS slots=$SLOTS queue=$QUEUE"

worker() {
    local slot=$1 pin="" id cmd t0 rc info
    if [[ -n "$CPU_LIST" ]]; then
        local first=$(( slot * SLOT_CPUS + 1 )) last=$(( slot * SLOT_CPUS + SLOT_CPUS ))
        pin="taskset -c $(echo "$CPU_LIST" | cut -d' ' -f"$first-$last" | tr ' ' ',')"
    fi
    while IFS=$'\t' read -r id cmd; do
        [[ -z "$id" || "$id" == \#* ]] && continue
        [[ -e "$QDIR/done/$id" ]] && continue
        (( SECONDS > CLAIM_UNTIL_H * 3600 )) && break
        mkdir "$QDIR/claims/$id" 2>/dev/null || continue
        echo "$JOB $HOST slot=$slot $(now)" > "$QDIR/claims/$id/owner"
        echo "[$(now)] slot $slot start $id"
        t0=$SECONDS
        $pin bash -c "$cmd" > "$QDIR/logs/$id.log" 2>&1
        rc=$?
        info="rc=$rc secs=$(( SECONDS - t0 )) host=$HOST job=$JOB"
        if (( rc == 0 )); then
            echo "$info" > "$QDIR/done/$id"
            rm -f "$QDIR/failed/$id"
        else
            echo "$info" > "$QDIR/failed/$id"
        fi
        echo "[$(now)] slot $slot end $id $info"
    done < "$TASKS"
}

for (( s = 0; s < SLOTS; s++ )); do
    worker "$s" &
done
wait
echo "[$(now)] no more claimable tasks in $QUEUE for job $JOB"
