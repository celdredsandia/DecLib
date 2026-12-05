#!/usr/bin/env bash
# Print the GoogleTest and pytest summaries of every test in the last CTest
# run. CTest shows a test's output only when it fails; this shows how many
# tests each CTest entry ran, passed and skipped.
# Usage: tools/test-summary.sh [build-dir]
log="${1:-build}/Testing/Temporary/LastTest.log"
if [[ ! -f "$log" ]]; then
  echo "no CTest log at $log" >&2
  exit 1
fi
sed 's/\x1b\[[0-9;]*m//g' "$log" | awk '
  /^[0-9]+\/[0-9]+ Test: / { name = $3; next }
  /^\[==========\] .* ran\./ || /^\[  (PASSED|SKIPPED|FAILED) +\]/ ||
  /^=* *[0-9]+ (passed|failed|error).* in [0-9.]+s/ || /^SKIPPED \[/ {
    if (name != shown) { print "== " name; shown = name }
    print "   " $0
  }'
