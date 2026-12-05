#!/bin/bash
# 2026-11-26 failure diagnosis of run lr25gj5b (one interactive GPU job, <= 1 h). Outputs in ~/smo_eval/diag/.
#  background : paper App. E feasibility check on every packed clip (CPU, 13 workers)  -> appE_all.csv
#  1) steps 2+3b: diagnosis rollouts (terminations disarmed) + world-model-vs-sim 8-step check, it319k and it100k
#  2) videos of selected failures (it319k, it100k)
#  3) step 3a : benchmark of the same clip subset at checkpoints v25 … v300 (v100/v319 full evals exist) -> ckpt_eval/
# Launched by ~/smo_eval/chain_diag.sh (srun on gpuA40x4-interactive,gpuA100x4-interactive).
set -uo pipefail
unset PYTHONPATH
export UV_NO_SYNC=1
PY=/work/nvme/bjdf/jgao15/venvs/supermimic_official/bin/python
WS=/work/nvme/bjdf/jgao15/SuperMimic_official
D=$HOME/smo_eval/diag
R=${WANDB_ENTITY}/supermimic/lr25gj5b
export WANDB_DIR=$HOME/smo_eval/wandb WANDB_BASE_URL=https://api.forge.coreweave.com
FILTER='iterations limit reached|To disable the print warning'
mkdir -p "$D/ckpt_eval" "$D/videos" "$D/.bin" "$WANDB_DIR"
ck() {
  case $1 in
    v319) echo /work/hdd/bjdf/jgao15/supermimic_official/logs/SuperMimic-GenCoord-G1/2026-11-25_15-40-42 ;;
    v100) echo /work/hdd/bjdf/jgao15/supermimic_official/ckpt/lr25gj5b_it100k ;;
    *) echo "$HOME/smo_eval/ckpt/lr25gj5b_$1" ;;
  esac
}
echo "host=$(hostname) job=${SLURM_JOB_ID:-} start=$(date -Iseconds)"
nvidia-smi --query-gpu=name,memory.total --format=csv

$PY $HOME/smo_eval/appE_check.py --all --workers 13 --out "$D/appE_all.csv" > "$D/appE_all.log" 2>&1 &
APPE=$!

for v in v319 v100; do
  echo "== diag rollouts $v ($(date -Iseconds))"
  $PY $HOME/smo_eval/diag_rollouts.py --wandb-path "$R" --ckpt-dir "$(ck $v)" --motion-file "$D/diag_packed" \
    --out "$D/diag_$v.npz" --post 2 2>&1 | grep --line-buffered -v -E "$FILTER"
done

echo "== videos ($(date -Iseconds))"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
ln -sf "$($PY -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$D/.bin/ffmpeg"
export PATH="$D/.bin:$PATH"
for v in v319 v100; do
  [ -f "$D/diag_$v.npz" ] || continue
  CL=$($PY - "$D/diag_$v.npz" "$D/video_names.txt" <<'EOF'
import sys, numpy as np
d = np.load(sys.argv[1]); want = [x.strip() for x in open(sys.argv[2]) if x.strip()]
failed = {str(n) for n, f in zip(d["names"], d["fail_step"]) if f >= 0}
print(" ".join(n for n in want if n in failed))
EOF
)
  [ -n "$CL" ] || continue
  mkdir -p "$D/videos/$v"
  $PY $WS/delta/render_rollout.py --traj "$D/diag_$v.npz" --out-dir "$D/videos/$v" --fps 25 --width 960 \
    --height 540 --distance 3.3 --elevation -10 --clips $CL --concat "$D/videos/$v/all_failures.mp4" 2>&1 | tail -5
done

for v in v25 v50 v150 v200 v250 v300; do  # v100 / v319: full evals exist
  echo "== ckpt eval $v ($(date -Iseconds))"
  $PY $WS/delta/eval_tracking.py --wandb-path "$R" --ckpt-dir "$(ck $v)" --motion-file "$D/eval_packed" \
    --num-envs 4096 --out "$D/ckpt_eval/$v.json" 2>&1 | grep --line-buffered -v -E "$FILTER" \
    | grep -E '^\[eval\] [0-9]+ clips on|"failed"|"mean_norm_return"|Error|error'
done

echo "== waiting for App. E ($(date -Iseconds))"
wait $APPE
tail -2 "$D/appE_all.log"
ls -la "$D" "$D/ckpt_eval"
echo "end=$(date -Iseconds)"
