#!/usr/bin/env bash
# Drop the generated kernels a CI job restored but did not load, so the kernel
# cache it saves holds only what the tests use now.
# Usage: tools/prune-kernel-cache.sh mark <dir>...   (after restoring)
#        tools/prune-kernel-cache.sh prune <dir>...  (after the tests)
# `mark` sets the access time of every kernel library to 2000-01-01; loading
# one reads it, which moves its access time to now (relatime updates an access
# time older than a day). `prune` removes each library still dated 2000 with
# its source and log, the compiler's leftover temporaries and the precompiled
# header (rebuilt in a minute, and specific to the runner's compiler). Of the
# kernels it keeps, it drops the sources and logs, which nothing reads once the
# library exists, and strips the libraries: a quarter of the size. A library
# that still has its source was compiled by this run. The index files
# (index_<fingerprint>.txt: which kernels a program has, src/ir/fingerprint.hpp)
# are marked and dropped the same way, and dropped with their library. When the
# run compiled a kernel or wrote an index file, the line `new=true` goes to
# $GITHUB_OUTPUT.
set -euo pipefail
mode="$1"
shift
new=0
written=0
for dir in "$@"; do
  [[ -d "$dir" ]] || continue
  case "$mode" in
    mark)
      find "$dir" -maxdepth 1 \( -name 'declib_*.so' -o -name 'index_*.txt' \) -exec touch -a -d 2000-01-01 {} +
      touch "$dir/.marked"
      ;;
    prune)
      kept=0
      dropped=0
      while IFS= read -r -d '' so; do
        if [[ $(stat -c %X "$so") -lt 946771200 ]]; then # 2000-01-02
          rm -f "$so" "${so%.so}.cpp" "${so%.so}.log"
          dropped=$((dropped + 1))
        else
          kept=$((kept + 1))
          if [[ -f "${so%.so}.cpp" ]]; then
            new=$((new + 1))
            strip --strip-unneeded "$so"
            rm -f "${so%.so}.cpp" "${so%.so}.log"
          fi
        fi
      done < <(find "$dir" -maxdepth 1 -name 'declib_*.so' -print0)
      entries=0
      while IFS= read -r -d '' entry; do
        read_at=$(stat -c %X "$entry") # before the next line reads it
        read -r key _ < "$entry" || true
        if [[ $read_at -lt 946771200 && ! "$entry" -nt "$dir/.marked" ]] ||
          [[ "$key" != too_long && ! -f "$dir/declib_$key.so" ]]; then
          rm -f "$entry"
        else
          entries=$((entries + 1))
          if [[ "$entry" -nt "$dir/.marked" ]]; then written=$((written + 1)); fi
        fi
      done < <(find "$dir" -maxdepth 1 -name 'index_*.txt' -print0)
      rm -f "$dir/.marked"
      # Temporaries carry the compiling process id: declib_<key>.<pid>.cpp.
      find "$dir" -maxdepth 1 \( -name 'declib_*.*.*' -o -name 'index_*.tmp' \) -delete
      find "$dir" -maxdepth 1 -name 'pch-*' -exec rm -rf {} +
      echo "$dir: kept $kept kernels and $entries index entries, dropped $dropped unused, $(du -sh "$dir" | cut -f1) in all"
      ;;
    *)
      echo "usage: $0 mark|prune <dir>..." >&2
      exit 1
      ;;
  esac
done
if [[ "$mode" == prune ]]; then
  echo "$new kernels compiled and $written index entries written by this run"
  if [[ $((new + written)) -gt 0 && -n "${GITHUB_OUTPUT:-}" ]]; then echo "new=true" >> "$GITHUB_OUTPUT"; fi
fi
