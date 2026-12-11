#!/bin/bash
# Replace this machine's absolute paths in tracked text files with $MARS_ASSETS / $HOME before committing.
# Usage (repo root): MARS_ASSETS=/path/to/mars-assets scripts/scrub_paths.sh
set -euo pipefail
: "${MARS_ASSETS:?set MARS_ASSETS}"
files=$(git ls-files -m -o --exclude-standard | grep -vE '\.(pdf|png|npz)$' || true)
[ -n "$files" ] || exit 0
for f in $files; do
  [ -f "$f" ] || continue
  sed -i -e "s#${MARS_ASSETS%/}#\$MARS_ASSETS#g" -e "s#${HOME%/}#\$HOME#g" "$f"
done
echo "scrubbed: $(echo "$files" | wc -w) file(s)"
