#!/bin/bash
# BONES-SEED tracking benchmark (paper App. F.1 protocol) of an official SuperMimic run, all 142,218 packed clips
# queued over 4096 envs. Expected ~15-30 min on one A40 -> interactive partition (user rule for <= 1 h jobs):
#   setsid nohup srun -A bjdf-delta-gpu -p gpuA40x4-interactive,gpuA100x4-interactive --nodes=1 --ntasks=1 \
#     --gpus-per-node=1 --cpus-per-task=16 --mem=60G --time=01:00:00 -J smo-eval-bones \
#     --mail-type=BEGIN,END,FAIL --mail-user=you@example.edu \
#     bash /work/nvme/bjdf/jgao15/SuperMimic_official/delta/eval_boneseed.sh \
#     > /work/hdd/bjdf/jgao15/logs/smo-eval-bones-$(date +%Y%m%d-%H%M).out 2>&1 < /dev/null &
# Overrides (env): RUN, CKPT_DIR, OUT, NUM_ENVS.
set -euo pipefail
unset PYTHONPATH
export UV_NO_SYNC=1
PY=/work/nvme/bjdf/jgao15/venvs/supermimic_official/bin/python
WS=/work/nvme/bjdf/jgao15/SuperMimic_official
O=/work/hdd/bjdf/jgao15/supermimic_official
export WANDB_DIR=$O/wandb
export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.forge.coreweave.com}
RUN=${RUN:-${WANDB_ENTITY}/supermimic/d3chonww}
CKPT_DIR=${CKPT_DIR:-$O/logs/SuperMimic-GenCoord-G1/2026-11-18_07-27-39}
OUT=${OUT:-$O/eval/boneseed_d3chonww}
NUM_ENVS=${NUM_ENVS:-4096}
mkdir -p "$OUT"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} start=$(date -Iseconds) run=$RUN ckpt=$CKPT_DIR envs=$NUM_ENVS"
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 120 > "$OUT/gpu.csv" &

# MuJoCo-Warp prints millions of harmless "iterations limit reached" lines; drop them.
$PY $WS/delta/eval_tracking.py --wandb-path "$RUN" --ckpt-dir "$CKPT_DIR" \
  --motion-file "$O/data/bones_seed_packed" --num-envs "$NUM_ENVS" --out "$OUT/results.json" 2>&1 \
  | grep --line-buffered -v -E 'iterations limit reached|To disable the print warning'
ls -la "$OUT"
echo "end=$(date -Iseconds)"
