#!/bin/bash
# 2026-11-30: ONNX closed-loop rollouts of lr25gj5b it319k on the 3 deploy clips (deploy_check.py --mode onnx
# --save-rollouts) + videos (delta/render_rollout.py; solid = ONNX policy in sim, blue ghost = reference).
# Outputs: ~/smo_eval/deploy/results_it319k/{onnx_rollouts.npz, videos/*.mp4, videos/web/*.mp4}
set -uo pipefail
unset PYTHONPATH
export UV_NO_SYNC=1
PY=/work/nvme/bjdf/jgao15/venvs/supermimic_official/bin/python
WS=/work/nvme/bjdf/jgao15/SuperMimic_official
D=$HOME/smo_eval/deploy
OUT=$D/results_it319k
V=$OUT/videos
CKPT=/work/hdd/bjdf/jgao15/supermimic_official/logs/SuperMimic-GenCoord-G1/2026-11-25_15-40-42
R=${WANDB_ENTITY}/supermimic/lr25gj5b
export WANDB_DIR=$HOME/smo_eval/wandb WANDB_BASE_URL=https://api.forge.coreweave.com
FILTER='iterations limit reached|To disable the print warning|pthread_setaffinity'
mkdir -p "$V/web" "$D/.bin"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} start=$(date -Iseconds)"

echo "== onnx closed loop + save rollouts ($(date -Iseconds))"
$PY "$D/deploy_check.py" --mode onnx --wandb-path "$R" --ckpt-dir "$CKPT" --motion-dir "$D/clips" \
  --out-dir "$OUT" --save-rollouts "$OUT/onnx_rollouts.npz" 2>&1 | grep --line-buffered -v -E "$FILTER" \
  | grep --line-buffered -E "^\[deploy\]|Error|error|Traceback|onnx_max"

echo "== render ($(date -Iseconds))"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
ln -sf "$($PY -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$D/.bin/ffmpeg"
export PATH="$D/.bin:$PATH"
$PY $WS/delta/render_rollout.py --traj "$OUT/onnx_rollouts.npz" --out-dir "$V" --fps 25 --width 1280 \
  --height 720 --distance 3.0 --elevation -12 \
  --clips playing_recorder_R_003__A285 victory_dance_macarena_R_001__A321_M walk_randdir_relax_003__A005 \
  --titles "playing_recorder_R_003__A285=Playing recorder (ONNX policy)" \
           "victory_dance_macarena_R_001__A321_M=Macarena (ONNX policy)" \
           "walk_randdir_relax_003__A005=Walk, random directions (ONNX policy)" \
  --concat "$V/all_onnx.mp4" 2>&1 | tail -6

echo "== web copies ($(date -Iseconds))"
for f in "$V"/*.mp4; do
  ffmpeg -y -loglevel error -i "$f" -vf scale=960:-2 -c:v libx264 -preset slow -crf 27 -pix_fmt yuv420p \
    -movflags +faststart -an "$V/web/$(basename "$f")"
done
ls -la "$OUT" "$V" "$V/web"
echo "end=$(date -Iseconds)"
