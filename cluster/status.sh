#!/bin/bash
# Queue progress. Run from anywhere on the login node.
#
#   cluster/status.sh QUEUE                  # counts + running tasks with training progress
#   cluster/status.sh QUEUE --requeue-stale  # release claims whose SLURM job is gone
#   cluster/status.sh QUEUE --retry-failed   # release failed tasks so workers rerun them
set -u
QUEUE=${1:?queue name}; ACTION=${2:-}
cd "$(dirname "$0")/.."
LOG_ROOT=${LOG_ROOT:-$HOME/logs_qcec}
TASKS="${TASKS_DIR:-cluster/tasks}/$QUEUE.tsv"; QDIR="${QUEUE_ROOT:-$LOG_ROOT/queue}/$QUEUE"
mkdir -p "$QDIR/claims" "$QDIR/done" "$QDIR/failed" "$QDIR/logs"

total=$(grep -cv '^\(#\|$\)' "$TASKS")
done_n=$(ls "$QDIR/done" | wc -l | tr -d " ")
failed_n=$(ls "$QDIR/failed" | wc -l | tr -d " ")
running=() stale=()
for claim in "$QDIR"/claims/*/; do
    [[ -d "$claim" ]] || continue
    id=$(basename "$claim")
    [[ -e "$QDIR/done/$id" || -e "$QDIR/failed/$id" ]] && continue
    job=$(cut -d' ' -f1 "$claim/owner" 2>/dev/null || echo "?")
    if [[ "$job" != local ]] && command -v squeue >/dev/null && [[ -z "$(squeue -h -j "$job" 2>/dev/null)" ]]; then
        stale+=("$id")
    else
        running+=("$id")
    fi
done
claimed=$(ls "$QDIR/claims" | wc -l | tr -d " ")
echo "$QUEUE: total=$total done=$done_n failed=$failed_n running=${#running[@]} stale=${#stale[@]} pending=$(( total - claimed ))"

for id in ${running[@]+"${running[@]}"}; do
    steps=$(grep -o 'total_timesteps *| *[0-9]*' "$QDIR/logs/$id.log" 2>/dev/null | tail -1 | grep -o '[0-9]*$')
    printf '  running %-45s steps=%s\n' "$id" "${steps:-?}"
done
for id in ${stale[@]+"${stale[@]}"}; do echo "  stale   $id"; done
for f in "$QDIR"/failed/*; do [[ -e "$f" ]] && echo "  failed  $(basename "$f") $(cat "$f")"; done

if [[ "$ACTION" == --requeue-stale ]]; then
    for id in ${stale[@]+"${stale[@]}"}; do rm -rf "$QDIR/claims/$id"; done
    echo "released ${#stale[@]} stale claims"
elif [[ "$ACTION" == --retry-failed ]]; then
    n=0
    for f in "$QDIR"/failed/*; do
        [[ -e "$f" ]] || continue
        id=$(basename "$f"); rm -rf "$QDIR/claims/$id" "$f"; n=$(( n + 1 ))
    done
    echo "released $n failed tasks"
fi
