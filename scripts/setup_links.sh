#!/usr/bin/env bash
# Create ONLY the 2 read-only symlinks to HUGSIM.
# The other 10 directories in links/ are independent copies — DO NOT touch them.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POSTTRAIN_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HUGSIM_ROOT="$(cd "$POSTTRAIN_ROOT/../HUGSIM" && pwd)"

LINKS_DIR="$POSTTRAIN_ROOT/links"
mkdir -p "$LINKS_DIR"

echo "Creating symlinks in $LINKS_DIR ..."
echo "  HUGSIM_ROOT = $HUGSIM_ROOT"

# Only these 2 should be symlinks (read-only, large data)
declare -A SYMLINK_MAP=(
    ["outputs"]="$HUGSIM_ROOT/outputs"
    ["assets"]="$HUGSIM_ROOT/assets"
)

for name in "${!SYMLINK_MAP[@]}"; do
    target="${SYMLINK_MAP[$name]}"
    link="$LINKS_DIR/$name"
    if [ ! -e "$target" ]; then
        echo "  WARNING: target $target does not exist, skipping $name"
        continue
    fi
    if [ -L "$link" ]; then
        echo "  $name -> already linked (skipping)"
    else
        ln -sfn "$target" "$link"
        echo "  $name -> $target"
    fi
done

# Verify that the 10 independent copies exist
EXPECTED_COPIES=(sim gaussian_renderer scene utils eval_render configs_sim data hugsim_deps submodules ad_clients)
missing=0
for name in "${EXPECTED_COPIES[@]}"; do
    dir="$LINKS_DIR/$name"
    if [ ! -d "$dir" ]; then
        echo "  WARNING: independent copy $dir does not exist!"
        echo "           Restore from HUGSIM with: cp -r $HUGSIM_ROOT/${name} $dir"
        missing=$((missing + 1))
    fi
done

if [ $missing -gt 0 ]; then
    echo "  $missing independent copies missing. See warnings above."
else
    echo "  All 10 independent copies verified."
fi

echo "Done."
