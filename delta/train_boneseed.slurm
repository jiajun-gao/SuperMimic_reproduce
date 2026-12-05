#!/bin/bash
# Official SuperMimic training on BONES-SEED (packed, 142,218 clips, ~49.5M frames = ~14 GB on GPU), 1x A100.
# Needs the packed dir from pack_boneseed.slurm. Submit:
#   sbatch --export=ALL,ITERS=<N> [--dependency=afterok:<pack job>] \
#     /work/nvme/bjdf/jgao15/SuperMimic_official/delta/train_boneseed.slurm
# Optional overrides via --export: TASK, ITERS, RUN_NAME, MOTIONS, EXTRA (extra train.py args).
# No real resume (--runner.wandb_run_path only warm-starts the world model): --time must cover
# the run; checkpoints are saved every 1000 iterations (local + W&B), so a timeout keeps the last.
# Paper: >0.90 tracking, 25 falls in 3 h on 1x H100.
#SBATCH --job-name=smo-bones
#SBATCH --account=bjdf-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=08:00:00
#SBATCH --output=/work/hdd/bjdf/jgao15/logs/%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=you@example.edu
set -euo pipefail

unset PYTHONPATH
export UV_NO_SYNC=1
PY=/work/nvme/bjdf/jgao15/venvs/supermimic_official/bin/python
WS=/work/nvme/bjdf/jgao15/SuperMimic_official
OUT=/work/hdd/bjdf/jgao15/supermimic_official
export WANDB_DIR=$OUT/wandb
# `wandb login` stored the key for this host in ~/.netrc; wandb 0.24.2 defaults to api.wandb.ai.
export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.forge.coreweave.com}

TASK=${TASK:-SuperMimic-GenCoord-G1}
ITERS=${ITERS:?set ITERS, e.g. sbatch --export=ALL,ITERS=80000 ...}
RUN_NAME=${RUN_NAME:-boneseed-a100-${SLURM_JOB_ID}}
MOTIONS=${MOTIONS:-$OUT/data/bones_seed_packed}
EXTRA=${EXTRA:-}

echo "host=$(hostname) job=$SLURM_JOB_ID task=$TASK iters=$ITERS run=$RUN_NAME motions=$MOTIONS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
test -f "$MOTIONS/motion_ends.npy" || { echo "packed motions missing: $MOTIONS"; exit 1; }

# The runner writes logs/<task>/<timestamp>/ relative to cwd -> keep it on /work/hdd.
cd $OUT
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 600 > $OUT/logs/gpu-${SLURM_JOB_ID}.csv &
$PY $WS/supermimic/src/supermimic/scripts/train.py "$TASK" \
  --motion-file "$MOTIONS" \
  --runner.run-name "$RUN_NAME" \
  --runner.max-iterations "$ITERS" \
  $EXTRA
