#!/bin/bash
# 2026-12-04: end-to-end test that the public repo runs WITHOUT W&B: repo copy of delta/eval_tracking.py with
# --run-config + the committed checkpoint, on the 20 set-3 clips; W&B is made unreachable on purpose.
# Pass = runs through and per-clip returns match the 2026-11-26 full eval of it319k (results.json).
# Interactive GPU job, ~5-10 min (after job 24998874; interactive QOS = 1 job per user).
set -uo pipefail
unset PYTHONPATH
export UV_NO_SYNC=1 WANDB_MODE=disabled WANDB_BASE_URL=http://127.0.0.1:9 WANDB_API_KEY=invalid
PY=/work/nvme/bjdf/jgao15/venvs/supermimic_official/bin/python
R=$HOME/SuperMimic_reproduce
OUT=$HOME/smo_eval/deploy/test_runconfig
mkdir -p "$OUT"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} start=$(date -Iseconds)"
$PY "$R/delta/eval_tracking.py" --run-config "$R/checkpoints/lr25gj5b_it319k/run_config.json" \
  --ckpt-dir "$R/checkpoints/lr25gj5b_it319k" --motion-file "$HOME/smo_eval/deploy/set3/clips" \
  --num-envs 20 --out "$OUT/results.json" 2>&1 | grep --line-buffered -v -E "iterations limit reached|To disable the print warning"
$PY - "$OUT/results.json" <<'PYEOF'
import json, sys
new = {c["name"]: c for c in json.load(open(sys.argv[1]))["clips"]}
old = {c["name"]: c for c in json.load(open("/u/jgao15/smo_eval/boneseed_lr25gj5b_it319k/results.json"))["clips"] if c["name"] in new}
d = max(abs(new[n]["norm_return"] - old[n]["norm_return"]) for n in new)
f = sum(new[n]["failed"] != old[n]["failed"] for n in new)
print(f"[test] {len(new)} clips, max |return diff| vs full eval {d:.4f}, fail mismatches {f}")
print("[test] PASS" if d < 0.02 and f == 0 else "[test] CHECK")
PYEOF
echo "end=$(date -Iseconds)"
