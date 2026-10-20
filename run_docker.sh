#!/bin/bash
#SBATCH -N 1
#SBATCH --gpus=nvidia_geforce_rtx_3090:1
#SBATCH --exclude=deeplearn2, moro232

PHYS_DIR="/home/tomaciello/project"
echo "Nodo: $(hostname) | GPU: $CUDA_VISIBLE_DEVICES | Inizio: $(date)"

docker run --rm \
    -v "$PHYS_DIR":/workspace \
    -v /llms:/llms \
    -e TESI_BASE_DIR=/workspace \
    -e HF_HUB_CACHE=/llms/hub \
    --memory="30g" \
    --shm-size="8g" \
    --gpus '"device='"$CUDA_VISIBLE_DEVICES"'"' \
    acos_gliner25 \
    /workspace/run_notebook.sh "$1"

echo "Fine: $(date)"
