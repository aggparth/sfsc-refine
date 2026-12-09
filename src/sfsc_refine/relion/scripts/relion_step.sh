#!/bin/bash
# Run one prepared RELION step (a job folder holding command.txt) on the RELION machine.
#
# Usage, from the run folder:  bash relion_step.sh <job folder>
#
# Written into the run folder by `python -m sfsc_refine.pipelines.chlamy.relion_steps`, whose chain script calls it for each
# step in order. The command runs in its own process group at nice 10; the MPI processes and threads are fixed in command.txt.
# The whole group is stopped if MemAvailable falls below SFSC_MIN_FREE_GB GB (default 80), noted in watchdog.txt.
# Writes started.txt, relion.log and status.txt ("exit=<code>", then the time); exits with the command's code.
# SFSC_RELION_ENV, if set, names a file sourced first (PATH to RELION, thread settings).
if [ -n "${SFSC_RELION_ENV:-}" ]; then source "$SFSC_RELION_ENV"; fi
min_free=${SFSC_MIN_FREE_GB:-80}
cd "$(dirname "$0")" || exit 1
job=$1
[ -s "$job/command.txt" ] || { echo "no $job/command.txt"; exit 1; }
rm -f "$job/status.txt"
date +%F_%T > "$job/started.txt"
setsid nice -n 10 bash -c "$(cat "$job/command.txt")" > "$job/relion.log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  if [ "$avail" -lt "$min_free" ]; then echo "$(date +%F_%T) MemAvailable ${avail} GB < ${min_free} GB: stopped" >> "$job/watchdog.txt"; kill -- -$pid; break; fi
  sleep 10
done
wait $pid; rc=$?
printf 'exit=%s\n%s\n' "$rc" "$(date +%F_%T)" > "$job/status.txt"
exit $rc
