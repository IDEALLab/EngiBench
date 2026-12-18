#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    echo "Usage: $0 CORRECTED.sif INPUT.net NEW_OUTPUT.json" >&2
    exit 2
fi

image=$(realpath -e -- "$1")
input=$(realpath -e -- "$2")
outdir=$(realpath -e -- "$(dirname -- "$3")")
name=$(basename -- "$3")
if [[ -e "$outdir/$name" || -L "$outdir/$name" ]]; then
    echo "Output already exists: $outdir/$name" >&2
    exit 1
fi

expected=7357d9c2f7733a772d7f0d39b3b955647bb8685ad2dffde3c7105de77a7b827b
printf '%s  %s\n' "$expected" "$image" | sha256sum --check --status || {
    echo "Unexpected SHA-256 for the corrected PowerElectronics image: $image" >&2
    exit 1
}

exec apptainer run --cleanenv --containall --no-home --no-mount cwd \
    --bind "$input:/input.net:ro" --bind "$outdir:/measure" --pwd /tmp \
    "$image" /input.net "/measure/$name"
