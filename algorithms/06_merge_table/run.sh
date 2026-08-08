#!/bin/bash
# DPS wrapper. Positional inputs arrive IN THE ORDER REGISTERED in the YAML.
# File inputs are downloaded by DPS into ./input/ before this script runs.
set -euo pipefail
basedir=$(dirname "$(readlink -f "$0")")
mkdir -p output
# positional: tempo_dir hrrr_dir       file: aqs roads nlcd
tempo_dir=$1; hrrr_dir=$2
aqs=$(ls input/*aqs*.parquet | head -1)
roads=$(ls input/*road*.parquet | head -1)
nlcd=$(ls input/*nlcd*.parquet | head -1)
conda run --live-stream -n tempo_no2 python "${basedir}/merge_table.py" \
  --aqs "$aqs" --tempo-dir "$tempo_dir" --hrrr-dir "$hrrr_dir" \
  --roads "$roads" --nlcd "$nlcd"
