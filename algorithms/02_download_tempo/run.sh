#!/bin/bash
# DPS wrapper. Positional inputs arrive IN THE ORDER REGISTERED in the YAML.
# File inputs are downloaded by DPS into ./input/ before this script runs.
set -euo pipefail
basedir=$(dirname "$(readlink -f "$0")")
mkdir -p output
# positional: start end version
start=$1; end=$2; version=${3:-V03}
conda run --live-stream -n tempo_no2 python "${basedir}/download_tempo.py" \
  --start "$start" --end "$end" --version "$version"
