#!/bin/bash
# 2026-11-30: deploy check for 2 more clips (dancecards1_CD_normal_002__A008, neutral_dancecard_idle_turn_001__A537):
# ONNX export + closed loop (+ rollouts), stress test (6 conditions x 128), videos. Same code as the first 3 clips.
# Outputs: ~/smo_eval/deploy/results_it319k_set2/
set -uo pipefail
unset PYTHONPATH
export UV_NO_SYNC=1
PY=/work/nvme/bjdf/jgao15/venvs/supermimic_official/bin/python
WS=/work/nvme/bjdf/jgao15/SuperMimic_official
D=$HOME/smo_eval/deploy
OUT=$D/results_it319k_set2
V=$OUT/videos
CKPT=/work/hdd/bjdf/jgao15/supermimic_official/logs/SuperMimic-GenCoord-G1/2026-11-25_15-40-42
R=${WANDB_ENTITY}/supermimic/lr25gj5b
export WANDB_DIR=$HOME/smo_eval/wandb WANDB_BASE_URL=https://api.forge.coreweave.com
FILTER='iterations limit reached|To disable the print warning|pthread_setaffinity'
COMMON=(--wandb-path "$R" --ckpt-dir "$CKPT" --motion-dir "$D/clips2" --out-dir "$OUT")
mkdir -p "$V/web" "$D/.bin"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} start=$(date -Iseconds)"

echo "== onnx export + closed loop ($(date -Iseconds))"
$PY "$D/deploy_check.py" --mode onnx "${COMMON[@]}" --save-rollouts "$OUT/onnx_rollouts.npz" 2>&1 \
  | grep --line-buffered -v -E "$FILTER" | grep --line-buffered -E "^\[deploy\]|Error|error|Traceback|onnx_max"

echo "== render ($(date -Iseconds))"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
ln -sf "$($PY -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$D/.bin/ffmpeg"
export PATH="$D/.bin:$PATH"
$PY $WS/delta/render_rollout.py --traj "$OUT/onnx_rollouts.npz" --out-dir "$V" --fps 25 --width 1280 \
  --height 720 --distance 3.0 --elevation -12 \
  --clips neutral_dancecard_idle_turn_001__A537 dancecards1_CD_normal_002__A008 \
  --titles "neutral_dancecard_idle_turn_001__A537=Dance card, idle and turn (ONNX policy)" \
           "dancecards1_CD_normal_002__A008=Dance cards CD, travelling (ONNX policy)" 2>&1 | tail -4
for f in "$V"/*.mp4; do
  ffmpeg -y -loglevel error -i "$f" -vf scale=960:-2 -c:v libx264 -preset slow -crf 27 -pix_fmt yuv420p \
    -movflags +faststart -an "$V/web/$(basename "$f")"
done

for c in nominal dr_noise dr_noise_delay1 dr_noise_delay2 dr_noise_push_light dr_noise_push_mjlab; do
  echo "== stress $c ($(date -Iseconds))"
  $PY "$D/deploy_check.py" --mode stress --condition "$c" --reps 128 "${COMMON[@]}" 2>&1 \
    | grep --line-buffered -v -E "$FILTER" | grep --line-buffered -E "^\[deploy\]|Error|error|Traceback"
done

echo "== summary"
$PY - "$OUT" <<'EOF'
import json, os, sys
o = sys.argv[1]
for tag in ["onnx_closed_loop", "nominal", "dr_noise", "dr_noise_delay1", "dr_noise_delay2",
            "dr_noise_push_light", "dr_noise_push_mjlab"]:
    p = os.path.join(o, f"{tag}.json")
    if not os.path.exists(p):
        print(f"{tag:22s} MISSING"); continue
    for n, r in json.load(open(p))["clips"].items():
        extra = (f" obs_diff {r['onnx_max_obs_diff']:.1e} act_diff {r['onnx_max_action_diff']:.1e}"
                 if "onnx_max_obs_diff" in r else "")
        print(f"{tag:22s} {n:38s} falls {r['falls']:3d}/{r['rollouts']:3d} ret {r['norm_return_mean']:.3f} "
              f"(min {r['norm_return_min']:.3f}) drift {r['drift_max_m_mean']:.2f}/{r['drift_max_m_max']:.2f} m "
              f"force {r['peak_force_ratio_max']:.2f} {r['peak_force_top3']} qd {r['peak_joint_vel_max']:.1f}{extra}")
EOF
ls -la "$OUT" "$V/web"
echo "end=$(date -Iseconds)"
