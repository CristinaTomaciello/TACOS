#!/bin/bash
#SBATCH -N 1
#SBATCH --gpus=nvidia_geforce_rtx_3090:1
#SBATCH --exclude=deeplearn2,faretra
#SBATCH -J mvp
#SBATCH -o mvp_%j.out

PHYS_DIR="/home/tomaciello/project_other"
echo "Nodo: $(hostname) | GPU: $CUDA_VISIBLE_DEVICES | Inizio: $(date)"

docker run --rm \
    -v "$PHYS_DIR":/workspace \
    -w /workspace/multi-view-prompting-main \
    -e SEED="${SEED:-5}" \
    -e TRANSFORMERS_CACHE=/workspace/hf_cache \
    --memory="30g" \
    --shm-size="8g" \
    --gpus '"device='"$CUDA_VISIBLE_DEVICES"'"' \
    mvp_env \
    bash mvp_acos.sh "$@"

echo "Fine: $(date)"
