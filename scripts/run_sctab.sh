#!/bin/bash -l
#SBATCH --job-name=sctab_repro
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/reproduce_%j.out
#SBATCH --error=logs/reproduce_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"

module load apptainer

PROJECT="$PWD"
IMAGE="$PROJECT/environment/merlin-2302.sqsh"
OUTPUT="$PROJECT/results/run4_${SLURM_JOB_ID}"

mkdir -p "$OUTPUT"

echo "START: $(date)"
echo "JOB ID: $SLURM_JOB_ID"
echo "NODE: $(hostname)"

echo "=== HOST GPU ==="

nvidia-smi

echo "Host CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# Preserve the GPU assigned by Slurm
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
fi

echo "=== STARTING CONTAINER ==="

apptainer exec --cleanenv --nv \
    --bind "$PROJECT:$PROJECT" \
    --pwd "$PROJECT" \
    "$IMAGE" /bin/bash -c '

    set -e

    export PATH="/usr/local/bin:/usr/bin:/bin:$PATH"

    # Prioritize NVIDIA driver libraries supplied by Apptainer
    export LD_LIBRARY_PATH="/.singularity.d/libs:${LD_LIBRARY_PATH:-}"

    echo "=== TESTING CUDA ==="

    python -u scripts/check_cuda.py

    echo "=== STARTING SCTAB INFERENCE ==="

    python -u scripts/reproduce_sctab.py "$1"

' _ "$OUTPUT"

echo "JOB COMPLETED SUCCESSFULLY"
echo "END: $(date)"
