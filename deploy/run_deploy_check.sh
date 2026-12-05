#!/bin/bash
# 2026-11-30 pre-deployment check of lr25gj5b (final checkpoint it319k) on the 3 chosen clips.
#  1) ONNX export (one per clip) + closed-loop onnxruntime rollout through the numpy deploy obs builder
#  2) stress test of the PyTorch actor, 128 rollouts per clip per condition
# Outputs: ~/smo_eval/deploy/results_it319k/{onnx/<clip>/, *.json}. One interactive GPU job (<= 1 h):
#  srun -A bjdf-delta-gpu -p gpuA40x4-interactive,gpuA100x4-interactive --nodes=1 --ntasks=1 --gpus-per-node=1 \
#    --cpus-per-task=16 --mem=60G --time=01:00:00 -J smo-deploy --mail-type=BEGIN,END,FAIL \
#    --mail-user=you@example.edu bash ~/smo_eval/deploy/run_deploy_check.sh > LOG 2>&1
set -uo pipefail
unset PYTHONPATH
export UV_NO_SYNC=1
PY=/work/nvme/bjdf/jgao15/venvs/supermimic_official/bin/python
D=$HOME/smo_eval/deploy
OUT=${OUT:-$D/results_it319k}
CKPT=${CKPT:-/work/hdd/bjdf/jgao15/supermimic_official/logs/SuperMimic-GenCoord-G1/2026-11-25_15-40-42}
R=${WANDB_ENTITY}/supermimic/lr25gj5b
export WANDB_DIR=$HOME/smo_eval/wandb WANDB_BASE_URL=https://api.forge.coreweave.com
FILTER='iterations limit reached|To disable the print warning'
COMMON=(--wandb-path "$R" --ckpt-dir "$CKPT" --motion-dir "$D/clips" --out-dir "$OUT")
mkdir -p "$OUT" "$WANDB_DIR"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} start=$(date -Iseconds)"
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "== onnx export + closed loop ($(date -Iseconds))"
$PY "$D/deploy_check.py" --mode onnx "${COMMON[@]}" 2>&1 | grep --line-buffered -v -E "$FILTER"

[ "${ONNX_ONLY:-0}" = 1 ] && CONDS="" || CONDS="nominal dr_noise dr_noise_delay1 dr_noise_delay2 dr_noise_push_light dr_noise_push_mjlab"
for c in $CONDS; do
  echo "== stress $c ($(date -Iseconds))"
  $PY "$D/deploy_check.py" --mode stress --condition "$c" --reps 128 "${COMMON[@]}" 2>&1 \
    | grep --line-buffered -v -E "$FILTER"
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
              f"force {r['peak_force_ratio_max']:.2f} qd {r['peak_joint_vel_max']:.1f}{extra}")
EOF
ls -la "$OUT" "$OUT"/onnx/*
echo "end=$(date -Iseconds)"
