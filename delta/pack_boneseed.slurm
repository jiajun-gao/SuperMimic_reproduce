#!/bin/bash
# Pack the 142,218 existing BONES-SEED npz clips into the official packed layout (CPU work; a GPU
# partition with 1 GPU because bjdf-delta-cpu must not be used). Output (~14 GB, 9 files):
#   /work/hdd/bjdf/jgao15/supermimic_official/data/bones_seed_packed
# Submit: sbatch /work/nvme/bjdf/jgao15/SuperMimic_official/delta/pack_boneseed.slurm
#SBATCH --job-name=smo-bspack
#SBATCH --account=bjdf-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=/work/hdd/bjdf/jgao15/logs/%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=you@example.edu
set -euo pipefail

unset PYTHONPATH
export UV_NO_SYNC=1
PY=/work/nvme/bjdf/jgao15/venvs/supermimic_official/bin/python
WS=/work/nvme/bjdf/jgao15/SuperMimic_official

echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Iseconds)"
$PY $WS/delta/pack_boneseed.py --workers 32
ls -la /work/hdd/bjdf/jgao15/supermimic_official/data/bones_seed_packed
echo "end=$(date -Iseconds)"
