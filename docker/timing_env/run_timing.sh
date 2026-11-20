#!/bin/bash
#SBATCH -N 1
#SBATCH --gpus=nvidia_geforce_rtx_3090:1
#SBATCH --exclude=deeplearn2
#SBATCH -J timing
#SBATCH -o timing_%j.out
# Usage (from ~/project):
#   sbatch run_timing.sh bash run_all_timing.sh                       -> everything
#   sbatch run_timing.sh python time_joint.py --model gliner2 --domain laptop --version v2   -> one measurement
#   sbatch run_timing.sh python check_files.py                        -> only check the files

PHYS_DIR="/home/tomaciello/project"
echo "Nodo: $(hostname) | GPU: $CUDA_VISIBLE_DEVICES | Inizio: $(date)"

docker run --rm \
    -v "$PHYS_DIR":/workspace \
    -v /llms:/llms \
    -w /workspace/timing \
    -e TESI_BASE_DIR=/workspace \
    -e HF_HUB_CACHE=/llms/hub \
    --memory="30g" \
    --shm-size="8g" \
    --gpus '"device='"$CUDA_VISIBLE_DEVICES"'"' \
    timing_env \
    "$@"

echo "Fine: $(date)"
