#!/bin/bash
# Run one task line:  run_one.sh <task_id> <run_task.py arguments>
# Needs BUNDLE (this folder) and RUN_ROOT (where outputs go) in the environment.
# Skips the task when $RUN_ROOT/<task_id>/DONE exists, and always exits 0 so
# one failed task does not stop the others.
id=$1; shift
out="$RUN_ROOT/$id"
if [ -f "$out/DONE" ]; then
    echo "skip  $id (already done)"
    exit 0
fi
mkdir -p "$out"
start=$(date +%s)
cd "$BUNDLE" && python -u run_task.py --outdir "$out" "$@" > "$out/log.txt" 2>&1
rc=$?
echo "$( [ $rc -eq 0 ] && echo done || echo FAIL ) $id  rc=$rc  $(( $(date +%s) - start )) s"
exit 0
