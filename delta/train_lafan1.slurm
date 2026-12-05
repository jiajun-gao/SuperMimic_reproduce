#!/bin/bash
# Official SuperMimic training on LAFAN1 (40 clips), 1x A100.
# Submit (from anywhere):
#   sbatch --export=ALL,ITERS=<N> /work/nvme/bjdf/jgao15/SuperMimic_official/delta/train_lafan1.slurm
# Optional overrides via --export: TASK, ITERS, RUN_NAME, MOTIONS, EXTRA (extra train.py args).
# No real resume exists (--runner.wandb_run_path only warm-starts the world model),
# so --time must cover the whole run. Choose ITERS from the it/s measured in the debug run.
#SBATCH --job-name=smo-lafan1
#SBATCH --account=bjdf-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=04:00:00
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
ITERS=${ITERS:?set ITERS, e.g. sbatch --export=ALL,ITERS=20000 ...}
RUN_NAME=${RUN_NAME:-lafan1-a100-${SLURM_JOB_ID}}
MOTIONS=${MOTIONS:-$OUT/data/lafan1_npz/*.npz}
EXTRA=${EXTRA:-}

echo "host=$(hostname) job=$SLURM_JOB_ID task=$TASK iters=$ITERS run=$RUN_NAME"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# 1) Motion conversion (idempotent; ~1 min CPU, skipped if the 40 npz exist).
$PY $WS/delta/convert_lafan1.py

# 2) Train. The runner writes logs/<task>/<timestamp>/ relative to cwd -> keep it on /work/hdd.
cd $OUT
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 600 > $OUT/logs/gpu-${SLURM_JOB_ID}.csv &
$PY $WS/supermimic/src/supermimic/scripts/train.py "$TASK" \
  --motion-file "$MOTIONS" \
  --runner.run-name "$RUN_NAME" \
  --runner.max-iterations "$ITERS" \
  $EXTRA
