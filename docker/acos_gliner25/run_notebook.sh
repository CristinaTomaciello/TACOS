#!/bin/bash
set -e
NB_IN="/workspace/$1"
OUT_DIR="$(dirname "$NB_IN")/executed"
NB_NAME="$(basename "$NB_IN" .ipynb)"
mkdir -p "$OUT_DIR"
papermill "$NB_IN" "${OUT_DIR}/${NB_NAME}_$(date +%Y%m%d_%H%M%S).ipynb" \
          --log-output --kernel python3
