#!/bin/bash
#SBATCH -N 1
#SBATCH --gpus=nvidia_geforce_rtx_3090:1
#SBATCH --exclude=deeplearn2,moro232
#SBATCH -J caca
#SBATCH -o caca_%j.out

PHYS_DIR="/home/tomaciello/project_other"
echo "Nodo: $(hostname) | GPU: $CUDA_VISIBLE_DEVICES | Inizio: $(date)"

docker run --rm \
    -v "$PHYS_DIR":/workspace \
    -w /workspace/CACA_CODE \
    -e CKPT="$CKPT" \
    --memory="30g" \
    --shm-size="8g" \
    --gpus '"device='"$CUDA_VISIBLE_DEVICES"'"' \
    caca_env \
    "$@"

echo "Fine: $(date)"
