#!/bin/bash
# Continue a RELION 5 3D auto-refine from a finished iteration, for example with more threads, on the RELION machine.
#
# Usage:  setsid nohup bash relion_continue.sh <run folder holding run/> <NNN> <threads> > continue.log 2>&1 &
#
# The run must have written run/run_it<NNN>_optimiser.star. RELION continues from it into the same output name, so the finished
# run's run/run_data.star is where the import step expects it. The compute settings are those of the first command
# (--dont_combine_weights_via_disc, --pool 3, 3 MPI processes) with --j <threads>; nice 10. Nothing is deleted.
# RELION is stopped if MemAvailable falls below SFSC_MIN_FREE_GB GB (default 80), noted in watchdog.txt. Writes
# command_continue.txt, started_continue.txt, relion_continue.log and status.txt.
# SFSC_RELION_ENV, if set, names a file sourced first (PATH to RELION, thread settings).
if [ -n "${SFSC_RELION_ENV:-}" ]; then source "$SFSC_RELION_ENV"; fi
min_free=${SFSC_MIN_FREE_GB:-80}
cd "$1" || exit 1
opt="run/run_it$2_optimiser.star"
test -s "$opt" || { echo "missing $opt" > status.txt; exit 1; }
cmd="mpirun --bind-to none -n 3 relion_refine_mpi --continue $opt --o run/run --dont_combine_weights_via_disc --pool 3 --j $3"
echo "$cmd" > command_continue.txt
date +%F_%T > started_continue.txt
nice -n 10 $cmd > relion_continue.log 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  if [ "$avail" -lt "$min_free" ]; then echo "$(date +%F_%T) MemAvailable ${avail} GB < ${min_free} GB: stopped" >> watchdog.txt; kill $pid; break; fi
  sleep 20
done
wait $pid; rc=$?
echo "exit=$rc attempt=continue_from_it$2" > status.txt; date +%F_%T >> status.txt
