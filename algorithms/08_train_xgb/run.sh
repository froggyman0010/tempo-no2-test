#!/bin/bash
# DPS wrapper. Positional inputs arrive IN THE ORDER REGISTERED in the YAML.
# File inputs are downloaded by DPS into ./input/ before this script runs.
set -euo pipefail
basedir=$(dirname "$(readlink -f "$0")")
mkdir -p output
# positional: shap_sample              file: table
shap_sample=${1:-200000}
table=$(ls input/*.parquet | head -1)
conda run --live-stream -n tempo_no2 python "${basedir}/train_xgb.py" \
  --table "$table" --shap-sample "$shap_sample"
