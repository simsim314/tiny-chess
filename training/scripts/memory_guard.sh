#!/bin/sh
# Stops the given user unit when the machine runs out of memory, before the desktop starts thrashing, and
# starts it again with the launcher once memory has stayed above the resume level for a minute.
# Usage: memory_guard.sh <unit> <min available MB> [<resume available MB> <launcher>]
#
# A stop needs a sustained problem, not one low reading: either MemAvailable under the floor for
# STOP_CHECKS checks in a row (3 s apart), or the kernel's memory pressure (PSI "some avg10", the share of
# time tasks stall waiting for memory) above PSI_LIMIT percent. Brief dips while other apps allocate are
# ignored; real thrashing, which is what froze the desktop, shows up as pressure within seconds.
unit=$1; floor_kb=$(( $2 * 1024 )); resume_kb=$(( ${3:-0} * 1024 )); launcher=$4
psi_limit=${PSI_LIMIT:-10}; stop_checks=${STOP_CHECKS:-5}
marker="${XDG_RUNTIME_DIR:-/tmp}/$unit.guard-stopped"
log="${GUARD_LOG:-$HOME/.cache/$unit.guard.log}"  # Stops and starts, kept across reboots.
mkdir -p "$(dirname "$log")"
calm=0; low=0
while true; do
    available=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
    pressure=$(awk -F'[ =]' '/^some/ {print int($3)}' /proc/pressure/memory 2>/dev/null || echo 0)
    if systemctl --user is-active -q "$unit"; then
        calm=0
        if [ "$available" -lt "$floor_kb" ]; then low=$((low + 1)); else low=0; fi
        if [ "$low" -ge "$stop_checks" ] || [ "$pressure" -gt "$psi_limit" ]; then
            echo "$(date -Is) MemAvailable ${available} kB (floor ${floor_kb} kB, low for ${low} checks), memory pressure ${pressure}%: stopping $unit" | tee -a "$log"
            touch "$marker"
            systemctl --user stop "$unit"
            low=0
        fi
    elif [ -n "$launcher" ] && [ -e "$marker" ]; then  # Only units the guard stopped come back.
        if [ "$available" -gt "$resume_kb" ] && [ "$pressure" -le 1 ]; then calm=$((calm + 1)); else calm=0; fi
        if [ "$calm" -ge 20 ]; then
            echo "$(date -Is) MemAvailable ${available} kB > ${resume_kb} kB for a minute: starting $unit" | tee -a "$log"
            rm -f "$marker"
            calm=0
            "$launcher"
            sleep 120  # Let it load before judging memory again.
        fi
    fi
    sleep 3
done
