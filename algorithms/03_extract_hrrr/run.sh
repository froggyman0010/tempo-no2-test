#!/bin/bash
# DPS wrapper. Positional inputs arrive IN THE ORDER REGISTERED in the YAML.
# File inputs are downloaded by DPS into ./input/ before this script runs.
set -euo pipefail
basedir=$(dirname "$(readlink -f "$0")")
mkdir -p output
# positional: year month mode          file: stations (optional, points mode)
year=$1; month=$2; mode=${3:-points}
args=(--year "$year" --month "$month" --mode "$mode")
st=$(ls input/*.parquet 2>/dev/null | head -1 || true)
if [ -n "${st:-}" ]; then args+=(--stations "$st"); fi
conda run --live-stream -n tempo_no2 python "${basedir}/extract_hrrr.py" "${args[@]}"
