#!/bin/bash
# LAFAN1 tracking benchmark of an official SuperMimic run + demo videos. <= 1 h -> interactive partition
# (user rule). Run detached from the login node:
#   setsid nohup srun -A bjdf-delta-gpu -p gpuA40x4-interactive,gpuA100x4-interactive --nodes=1 --ntasks=1 \
#     --gpus-per-node=1 --cpus-per-task=16 --mem=60G --time=01:00:00 -J smo-eval-lafan1 \
#     --mail-type=BEGIN,END,FAIL --mail-user=you@example.edu \
#     bash /work/nvme/bjdf/jgao15/SuperMimic_official/delta/eval_lafan1.sh \
#     > /work/hdd/bjdf/jgao15/logs/smo-eval-lafan1-$(date +%Y%m%d-%H%M).out 2>&1 < /dev/null &
# Overrides (env): RUN (W&B entity/project/id), CKPT_DIR, OUT, CLIPS (videos), SECS (seconds per video).
set -euo pipefail
unset PYTHONPATH
export UV_NO_SYNC=1
PY=/work/nvme/bjdf/jgao15/venvs/supermimic_official/bin/python
WS=/work/nvme/bjdf/jgao15/SuperMimic_official
O=/work/hdd/bjdf/jgao15/supermimic_official
export WANDB_DIR=$O/wandb
export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.forge.coreweave.com}
RUN=${RUN:-${WANDB_ENTITY}/supermimic/p97n5bvh}
CKPT_DIR=${CKPT_DIR:-$O/logs/SuperMimic-GenCoord-G1/2026-11-16_11-41-46}
OUT=${OUT:-$O/eval/lafan1_p97n5bvh}
CLIPS=${CLIPS:-"walk1_subject1 run1_subject2 dance1_subject1 jumps1_subject1 fallAndGetUp1_subject1 fight1_subject2"}
SECS=${SECS:-20}
mkdir -p "$OUT/.bin"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} start=$(date -Iseconds) run=$RUN ckpt=$CKPT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv

# MuJoCo-Warp prints millions of harmless "iterations limit reached" lines; drop them.
FILTER='iterations limit reached|To disable the print warning'

$PY $WS/delta/eval_tracking.py --wandb-path "$RUN" --ckpt-dir "$CKPT_DIR" \
  --motion-file "$O/data/lafan1_npz/*.npz" --out "$OUT/results.json" \
  --save-rollouts "$OUT/rollouts.npz" 2>&1 | grep --line-buffered -v -E "$FILTER"

# Demo videos: solid robot = policy in sim, translucent blue = reference (same look as the old demo).
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
ln -sf "$($PY -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$OUT/.bin/ffmpeg"
export PATH="$OUT/.bin:$PATH"
# shellcheck disable=SC2086
$PY $WS/delta/render_rollout.py --traj "$OUT/rollouts.npz" --out-dir "$OUT" --fps 25 --seconds "$SECS" \
  --clips $CLIPS --concat "$OUT/demo_all.mp4"
ffmpeg -y -loglevel error -i "$OUT/demo_all.mp4" \
  -vf "fps=10,scale=560:-1,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer" "$OUT/demo_all.gif"
ls -la "$OUT"
echo "end=$(date -Iseconds)"
