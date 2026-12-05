#!/bin/bash
# BONES-SEED failure study of run d3chonww (iteration 68k), ~15 min on one GPU -> interactive partition:
#  1) re-run the benchmark on all 474 failed (name-filtered) clips + 2000 random passing clips with the CURRENT
#     code (MuJoCo 4 + new G1 ankle model) to see whether the failures are the same as in the old-simulator eval;
#  2) record rollouts of ~19 chosen clips with the failure terminations disarmed (sim keeps going 3 s after);
#  3) render one mp4 per clip (solid = policy, blue ghost = reference; label turns red at the failure).
#   setsid nohup srun -A bjdf-delta-gpu -p gpuA40x4-interactive,gpuA100x4-interactive --nodes=1 --ntasks=1 \
#     --gpus-per-node=1 --cpus-per-task=16 --mem=60G --time=01:00:00 -J smo-failvid \
#     --mail-type=BEGIN,END,FAIL --mail-user=you@example.edu \
#     bash /work/nvme/bjdf/jgao15/SuperMimic_official/delta/failure_videos.sh \
#     > /work/hdd/bjdf/jgao15/logs/smo-failvid-$(date +%Y%m%d-%H%M).out 2>&1 < /dev/null &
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
OUT=${OUT:-$O/eval/boneseed_d3chonww/failures}
FILTER='iterations limit reached|To disable the print warning'
mkdir -p "$OUT/.bin" "$OUT/videos"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} start=$(date -Iseconds) run=$RUN ckpt=$CKPT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "== 1) agreement eval (new simulator)"
$PY $WS/delta/eval_tracking.py --wandb-path "$RUN" --ckpt-dir "$CKPT_DIR" --motion-file "$OUT/agree_packed" \
  --num-envs 2474 --out "$OUT/agree_results_newsim.json" 2>&1 | grep --line-buffered -v -E "$FILTER"

echo "== 2) failure rollouts ($(date -Iseconds))"
$PY $WS/delta/failure_rollouts.py --wandb-path "$RUN" --ckpt-dir "$CKPT_DIR" --motion-file "$OUT/video_packed" \
  --out "$OUT/rollouts.npz" --post 3 2>&1 | grep --line-buffered -v -E "$FILTER"

echo "== 3) render ($(date -Iseconds))"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
ln -sf "$($PY -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$OUT/.bin/ffmpeg"
export PATH="$OUT/.bin:$PATH"
$PY $WS/delta/render_rollout.py --traj "$OUT/rollouts.npz" --out-dir "$OUT/videos" --fps 25 --width 960 --height 540 --distance 3.3 --elevation -10 \
  --concat "$OUT/videos/all_failures.mp4"
ls -la "$OUT" "$OUT/videos"
echo "end=$(date -Iseconds)"
