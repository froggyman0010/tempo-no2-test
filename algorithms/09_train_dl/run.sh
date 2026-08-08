#!/bin/bash
# DPS wrapper. Positional inputs arrive IN THE ORDER REGISTERED in the YAML.
# File inputs are downloaded by DPS into ./input/ before this script runs.
set -euo pipefail
basedir=$(dirname "$(readlink -f "$0")")
mkdir -p output
# positional: cubes_dir months val_months epochs
cubes_dir=$1; months=$2; val_months=$3; epochs=${4:-20}
conda run --live-stream -n tempo_no2 python "${basedir}/train_dl.py" \
  --cubes-dir "$cubes_dir" --months "$months" --val-months "$val_months" \
  --epochs "$epochs"
