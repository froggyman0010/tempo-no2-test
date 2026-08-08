#!/bin/bash
# DPS wrapper. Positional inputs arrive IN THE ORDER REGISTERED in the YAML.
# File inputs are downloaded by DPS into ./input/ before this script runs.
set -euo pipefail
basedir=$(dirname "$(readlink -f "$0")")
mkdir -p output
# positional: year month tempo_dir hrrr_grid    file: aqs roads_nc nlcd_nc
year=$1; month=$2; tempo_dir=$3; hrrr_grid=$4
aqs=$(ls input/*aqs*.parquet | head -1)
roads=$(ls input/*road*.nc | head -1)
nlcd=$(ls input/*nlcd*.nc | head -1)
conda run --live-stream -n tempo_no2 python "${basedir}/build_cubes.py" \
  --year "$year" --month "$month" --tempo-dir "$tempo_dir" --hrrr-grid "$hrrr_grid" \
  --aqs "$aqs" --roads-nc "$roads" --nlcd-nc "$nlcd"
