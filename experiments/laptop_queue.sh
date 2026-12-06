#!/bin/bash
# Unattended runner for the rebuttal evaluations on the laptop.
#
# Waits until $WAIT_PID exits (the run already in progress), then executes the lines of
# results/rebuttal/laptop_queue.txt one at a time, in order. The file is re-read before
# every step, so steps can be appended while it runs. Finished lines (any exit code) are
# recorded in laptop_queue.done; each step's output goes to results/rebuttal/logs/.
# All steps resume where they stopped, so restarting this script is safe.
#
#   WAIT_PID=<pid> nohup caffeinate -i bash experiments/laptop_queue.sh > results/rebuttal/laptop_queue.out 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
QUEUE=${QUEUE:-results/rebuttal/laptop_queue.txt}
DONE=${DONE:-results/rebuttal/laptop_queue.done}
LOGS=${LOGS:-results/rebuttal/logs}
mkdir -p "$LOGS"
touch "$DONE"
now() { date '+%Y-%m-%dT%H:%M:%S'; }

if [[ -n "${WAIT_PID:-}" ]]; then
    echo "[$(now)] waiting for pid $WAIT_PID"
    while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi

step=$(wc -l < "$DONE" | tr -d ' ')
while true; do
    line=$(grep -v '^[[:space:]]*#' "$QUEUE" | grep -v '^[[:space:]]*$' | grep -vxF -f "$DONE" | head -1)
    [[ -z "$line" ]] && break
    step=$(( step + 1 ))
    log=$(printf '%s/step_%02d.log' "$LOGS" "$step")
    echo "[$(now)] step $step START  $line  (log: $log)"
    t0=$SECONDS
    bash -c "$line" > "$log" 2>&1
    rc=$?
    echo "[$(now)] step $step END rc=$rc after $(( (SECONDS - t0) / 60 )) min"
    echo "$line" >> "$DONE"
done
echo "[$(now)] queue empty"
