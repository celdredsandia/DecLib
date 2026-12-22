#!/usr/bin/env bash
# Drop the generated kernels a CI job restored but did not load, so the kernel
# cache it saves holds only what the tests use now.
# Usage: tools/prune-kernel-cache.sh mark <dir>...   (after restoring)
#        tools/prune-kernel-cache.sh prune <dir>...  (after the tests)
# `mark` sets the access time of every kernel library to 2000-01-01; loading
# one reads it, which moves its access time to now (relatime updates an access
# time older than a day). `prune` removes each library still dated 2000 with
# its source and log, the compiler's leftover temporaries and the precompiled
# header (rebuilt in a minute, and specific to the runner's compiler).
set -euo pipefail
mode="$1"
shift
for dir in "$@"; do
  [[ -d "$dir" ]] || continue
  case "$mode" in
    mark)
      find "$dir" -maxdepth 1 -name 'declib_*.so' -exec touch -a -d 2000-01-01 {} +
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
        fi
      done < <(find "$dir" -maxdepth 1 -name 'declib_*.so' -print0)
      # Temporaries carry the compiling process id: declib_<key>.<pid>.cpp.
      find "$dir" -maxdepth 1 -name 'declib_*.*.*' -delete
      find "$dir" -maxdepth 1 -name 'pch-*' -exec rm -rf {} +
      echo "$dir: kept $kept kernels, dropped $dropped unused, $(du -sh "$dir" | cut -f1) in all"
      ;;
    *)
      echo "usage: $0 mark|prune <dir>..." >&2
      exit 1
      ;;
  esac
done
