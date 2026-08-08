#!/bin/bash
# DPS build script: creates/updates the shared conda env inside the worker container.
set -euo pipefail
basedir=$(dirname "$(readlink -f "$0")")
if conda env list | grep -q "^tempo_no2 "; then
  conda env update -n tempo_no2 -f "${basedir}/environment.yaml" --prune
else
  conda env create -n tempo_no2 -f "${basedir}/environment.yaml"
fi
