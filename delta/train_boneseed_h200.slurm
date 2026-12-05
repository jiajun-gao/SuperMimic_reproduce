#!/bin/bash
# BONES-SEED retrain matching the paper as closely as the released code allows, 1x H200, 10 h (user request; was 12 h
# 2026-11-18). Differences from the first run (job 23992264, code defaults, unfiltered):
#   data      filtered packed dir (delta/filter_packed.py; ~129k clips, paper App. E approximation)
#   policy    actor_obs=proprio, history_length=10 (last 10 noisy proprio frames, paper Table A.1)
#   noise     none: upstream 7e94b07 (2026-11-15) removed action noise in data collection (with Muon +
#             history 10 it caused 2,315 vs 1 fails on 129,514 clips); the paper table lists N(0, 0.12)
#   lr        cosine decay to 0.03x over 250k iterations, then constant (paper Table A.5; local runner patch)
#   length    320k iterations (paper) or the 10 h limit, whichever first; checkpoint every 1000 it
# Everything else (world model, H=32, batches, Adam/Muon, clipping, gamma, lambda, 4096 envs, replay, UTD 0.4,
# reward, termination, DR) already equals the paper. Billing: max(GPU 3000, CPU 12x250, mem 60x12) = 3000/h,
# i.e. ~30 A100-hours for 10 h. Keep <= 12 CPUs (H200 CPU weight is 250).
#   sbatch /work/nvme/bjdf/jgao15/SuperMimic_official/delta/train_boneseed_h200.slurm
#SBATCH --job-name=smo-bones-h200
#SBATCH --account=bjdf-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=10:00:00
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
export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.forge.coreweave.com}

ITERS=${ITERS:-320000}
RUN_NAME=${RUN_NAME:-boneseed-paper-h200-${SLURM_JOB_ID}}
DATA=${DATA:-$OUT/data/bones_seed_filtered}
EXTRA=${EXTRA:-}

echo "host=$(hostname) job=$SLURM_JOB_ID iters=$ITERS run=$RUN_NAME data=$DATA start=$(date -Iseconds)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
[ -f "$DATA/motion_ends.npy" ] || $PY $WS/delta/filter_packed.py --output "$DATA"

# The runner writes logs/<task>/<timestamp>/ relative to cwd -> keep it on /work/hdd.
cd $OUT
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 600 > $OUT/logs/gpu-${SLURM_JOB_ID}.csv &
# MuJoCo-Warp prints millions of harmless "iterations limit reached" lines; drop them (the BONES log was 392 MB).
$PY $WS/supermimic/src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file "$DATA" \
  --runner.run-name "$RUN_NAME" \
  --runner.max-iterations "$ITERS" \
  --runner.actor-obs proprio --runner.history-length 10 \
  --runner.lr-schedule cosine --runner.lr-decay-iterations 250000 --runner.lr-final-ratio 0.03 \
  $EXTRA 2>&1 | grep --line-buffered -v -E 'iterations limit reached|To disable the print warning'
