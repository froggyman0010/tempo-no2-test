#!/bin/bash
# DPS wrapper. Positional inputs arrive IN THE ORDER REGISTERED in the YAML.
# File inputs are downloaded by DPS into ./input/ before this script runs.
set -euo pipefail
basedir=$(dirname "$(readlink -f "$0")")
mkdir -p output
# positional: years grid_flag          file: stations (required)
years=${1:-2023,2024}; grid_flag=${2:-true}
st=$(ls input/*.parquet | head -1)
args=(--years "$years" --stations "$st")
if [ "$grid_flag" = "true" ]; then args+=(--grid); fi
conda run --live-stream -n tempo_no2 python "${basedir}/nlcd_isp.py" "${args[@]}"
