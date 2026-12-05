#!/bin/bash
# Policy inference latency benchmark (lr25gj5b it319k). ~5-10 min. Run as an interactive GPU job, e.g. H200:
#  srun -A bjdf-delta-gpu -p gpuH200x8-interactive --nodes=1 --ntasks=1 --gpus-per-node=1 --cpus-per-task=8 \
#    --mem=40G --time=00:30:00 -J smo-bench --mail-type=BEGIN,END,FAIL --mail-user=you@example.edu \
#    bash ~/smo_eval/deploy/bench_gpu.sh > ~/smo_eval/logs/smo-bench-h200-$(date +%Y%m%d-%H%M).out 2>&1
set -uo pipefail
unset PYTHONPATH
export UV_NO_SYNC=1
PY=/work/nvme/bjdf/jgao15/venvs/supermimic_official/bin/python
D=$HOME/smo_eval/deploy
export WANDB_DIR=$HOME/smo_eval/wandb WANDB_BASE_URL=https://api.forge.coreweave.com
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
echo "host=$(hostname) job=${SLURM_JOB_ID:-} gpu=$GPU start=$(date -Iseconds)"
$PY "$D/bench_gpu.py" \
  --wandb-path ${WANDB_ENTITY}/supermimic/lr25gj5b \
  --ckpt-dir /work/hdd/bjdf/jgao15/supermimic_official/logs/SuperMimic-GenCoord-G1/2026-11-25_15-40-42 \
  --motion-dir "$D/clips" \
  --onnx "$D/results_it319k/onnx/playing_recorder_R_003__A285/policy.onnx" \
  --out-dir "$D/bench_$GPU" 2>&1 | grep --line-buffered -v -E "iterations limit reached|To disable the print warning"
echo "end=$(date -Iseconds)"
