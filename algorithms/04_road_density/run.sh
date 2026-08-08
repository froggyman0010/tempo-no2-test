#!/bin/bash
# DPS wrapper. Positional inputs arrive IN THE ORDER REGISTERED in the YAML.
# File inputs are downloaded by DPS into ./input/ before this script runs.
set -euo pipefail
basedir=$(dirname "$(readlink -f "$0")")
mkdir -p output
# positional: source mtfcc             file: stations (optional)
source_arg=${1:-PRISEC}; mtfcc=${2:-S1100,S1200}
args=(--source "$source_arg" --mtfcc "$mtfcc")
st=$(ls input/*.parquet 2>/dev/null | head -1 || true)
if [ -n "${st:-}" ]; then args+=(--stations "$st"); fi
conda run --live-stream -n tempo_no2 python "${basedir}/road_density.py" "${args[@]}"
