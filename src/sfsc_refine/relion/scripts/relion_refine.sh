#!/bin/bash
# RELION 5 3D auto-refine of one prepared data set, run on the RELION machine.
#
# Usage:  setsid nohup bash relion_refine.sh <folder holding relion_work/> [threads] > launcher.log 2>&1 &
#
# relion_work/ is written by `python -m sfsc_refine.relion.prepare`: the inputs, their SHA256SUMS, and command.txt, the
# exact relion_refine_mpi command. This script
#   - checks the inputs against SHA256SUMS and stops if they differ;
#   - runs command.txt with `mpirun --bind-to none`, at nice 10; with [threads], --j is set to it (3 MPI processes x threads
#     must fit the cores the machine allows);
#   - stops RELION if MemAvailable falls below SFSC_MIN_FREE_GB GB (default 80), noting it in watchdog.txt;
#   - when RELION fails with "zero non-zero weights" before iteration 1, starts again from scratch, at most 3 attempts;
#     an earlier attempt's run/ is kept as run_attempt<N> and its log as relion_attempt<N>.log;
#   - writes command_run.txt, started.txt, relion.log and status.txt ("exit=<code> attempt=<n>", then the time).
# SFSC_RELION_ENV, if set, names a file sourced first (PATH to RELION, thread settings).
if [ -n "${SFSC_RELION_ENV:-}" ]; then source "$SFSC_RELION_ENV"; fi
min_free=${SFSC_MIN_FREE_GB:-80}
cd "$1/relion_work" || exit 1
sha256sum -c --quiet SHA256SUMS || { echo "inputs differ from SHA256SUMS" > status.txt; exit 1; }
cmd=$(cat command.txt)
cmd=${cmd/mpirun -n 3/mpirun --bind-to none -n 3}
if [ -n "${2:-}" ]; then cmd=$(echo "$cmd" | sed -E "s/--j [0-9]+/--j $2/"); fi
echo "$cmd" > command_run.txt
for attempt in 1 2 3; do
  if [ -d run ]; then mv run "run_attempt$attempt"; fi
  mkdir -p run
  date +%F_%T > started.txt; echo "attempt $attempt" >> started.txt
  nice -n 10 $cmd > relion.log 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    if [ "$avail" -lt "$min_free" ]; then echo "$(date +%F_%T) MemAvailable ${avail} GB < ${min_free} GB: stopped" >> watchdog.txt; kill $pid; break; fi
    sleep 20
  done
  wait $pid; rc=$?
  [ $rc -eq 0 ] && break
  if grep -q "zero non-zero weights were encountered" relion.log && [ ! -s run/run_it001_half1_model.star ]; then
    cp relion.log "relion_attempt$attempt.log"; continue
  fi
  break
done
echo "exit=$rc attempt=$attempt" > status.txt; date +%F_%T >> status.txt
