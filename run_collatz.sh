#!/bin/bash
# resumes from the last completed offset; each chunk = 1024 blocks = 2^42 numbers
CHUNK=1024
STATE=collatz_next_offset.txt
LOG=collatz_log.txt
[ -f "$STATE" ] || echo 1032 > "$STATE"
while true; do
  OFF=$(cat "$STATE")
  echo "=== $(date '+%F %T') offset $OFF ===" >> "$LOG"
  ./collatz_check tree_E71_K32.bin sieve3_J8.bin "$OFF" "$CHUNK" >> "$LOG" 2>&1
  RC=$?
  if [ $RC -ne 0 ]; then
    echo "STOPPED: exit $RC at offset $OFF (see $LOG)" | tee -a "$LOG"
    exit $RC
  fi
  echo $((OFF + CHUNK)) > "$STATE"
done
