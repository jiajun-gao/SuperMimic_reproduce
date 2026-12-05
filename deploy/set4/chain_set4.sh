#!/bin/bash
# 2026-12-05 (user approved): wait for the W&B-free test job 25001138 to leave the queue (interactive QOS = 1 job per
# user), run the set-4 test (run_set4.sh) as an interactive job, then after_set4.sh (report + GitHub push).
while squeue -h -j 25001138 2>/dev/null | grep -q .; do sleep 60; done
sleep 90   # let the W&B-test chain's srun release the slot
while squeue -h -u $USER -p gpuA40x4-interactive,gpuA100x4-interactive 2>/dev/null | grep -q .; do sleep 60; done
LOG=$HOME/smo_eval/logs/smo-deploy-set4-$(date +%Y%m%d-%H%M).out
echo "$LOG" > $HOME/smo_eval/deploy/set4/LOGPATH
srun -A bjdf-delta-gpu -p gpuA40x4-interactive,gpuA100x4-interactive --gpus-per-node=1 --cpus-per-task=16 --mem=60G \
  --time=01:00:00 -J smo-deploy-set4 --mail-type=BEGIN,END,FAIL --mail-user=you@example.edu \
  bash $HOME/smo_eval/deploy/set4/run_set4.sh > "$LOG" 2>&1 < /dev/null
bash $HOME/smo_eval/deploy/set4/after_set4.sh > $HOME/smo_eval/logs/after_set4.out 2>&1
echo "chain done $(date -Iseconds)" >> $HOME/smo_eval/logs/after_set4.out
