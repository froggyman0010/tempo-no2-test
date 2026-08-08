#!/bin/bash
# DPS wrapper. Positional inputs arrive IN THE ORDER REGISTERED in the YAML.
# File inputs are downloaded by DPS into ./input/ before this script runs.
set -euo pipefail
basedir=$(dirname "$(readlink -f "$0")")
mkdir -p output
# positional: start end
start=${1:-2023-08-02}; end=${2:-2025-06-30}
conda run --live-stream -n tempo_no2 python "${basedir}/download_aqs.py" \
  --start "$start" --end "$end"
