# SuperMimic (official code) on Delta: handoff

As of 2026-12-05 · Jiajun Gao

## Status at a glance

Training and evaluation are finished. LAFAN1 is reproduced, and the BONES-SEED return is reproduced. BONES-SEED
falls reach the paper's 1-GPU 3-hour number only with ~3× the training time. Deployment prep for a real Unitree
G1 is done in simulation: all 20 chosen test motions pass the stress tests up to a 20 ms delay.

| Piece | State |
|---|---|
| Environment (upstream `supermimic@deaf759`, `mjlab_research@6ea3e57`, our LR patch) | Installed, tests pass |
| LAFAN1 run `p97n5bvh` | Done: return 0.870, 1/40 falls (paper 0.82) |
| BONES-SEED run `d3chonww` (defaults, unfiltered) | Done: 105 falls on the aligned set, return 0.941 |
| BONES-SEED run `lr25gj5b` (paper settings, H200) | Done: 21 falls at 319k, 164 at ~3 h (paper 25 at 3 h) |
| Checkpoint sweep + failure diagnosis | Done (takeoff too slow is the main failure onset) |
| Deployment: ONNX export, 5 clips stress-tested | Done: 0 falls up to +20 ms latency; +40 ms fails |
| Real-robot test set 3 (20 clips) | Done 2026-12-05 (jobs 24998874 + 25000157): ONNX closed loop 0/20 falls, 0 falls in 12,800 stress runs ≤ 20 ms, +40 ms 182/2,560; report https://jiajun-gao.github.io/SuperMimic_reproduce/set3_report/ |
| Real-robot test | Not started |
| GitHub | Public: https://github.com/jiajun-gao/SuperMimic_reproduce (pushed 2026-12-04; personal details replaced by placeholders; `git clone --recursive` verified) |

## Start here (for the next agent or person)

1. Read this file, then `README.md`. On Delta also read
   `/work/nvme/bjdf/jgao15/SuperMimic_official/CLAUDE.md`: the owner's rules and contact details, not in git.
2. Owner's working rules: the owner decides and normally submits GPU jobs; submit only when asked. Bill
   account `bjdf-delta-gpu` only, never the CPU account. Jobs ≤ 1 h go on the interactive partitions, longer
   ones via `sbatch`. Installs run on the login node. Ask before deleting data, checkpoints or logs.
3. Sanity check (login node, 1 min):
   ```bash
   source <(sed -n '/^export UV_CACHE_DIR/,/^unset PYTHONPATH/p' ~/SuperMimic_reproduce/HANDOFF.md)  # env block below
   PY=$UV_PROJECT_ENVIRONMENT/bin/python
   $PY -c "import torch, mujoco, supermimic, mjlab; print(torch.__version__, mujoco.__version__)"
   git -C /work/nvme/bjdf/jgao15/SuperMimic_official/supermimic diff --stat   # expect only supermimic_runner.py
   squeue -u jgao15; quota | grep work
   ```
4. Continue with "Next steps" below. Job 24998874's result is the first thing to look at.

**W&B-free mode (2026-12-04).** The repo copies of `delta/eval_tracking.py` and `deploy/deploy_check.py`
accept `--run-config <json>` instead of `--wandb-path` (configs: `checkpoints/lr25gj5b_it319k/run_config.json`,
`results/run_configs/`). The JSON-loaded config was checked equal to the W&B one; the GPU end-to-end test
(`deploy/test_runconfig.sh`, W&B deliberately unreachable) PASSED on 2026-12-05 (job 25001138): 20 clips, max
return difference 0.0004 vs the full eval, same pass/fail on every clip. Live copies of both
scripts were synced with the repo on 2026-12-04 (plus the fix for > 5 clips in the ONNX closed loop).

**Live copies vs this repo.** The scripts in this repo are copies. The copies that jobs actually ran, with
absolute paths into them, are `/work/nvme/.../SuperMimic_official/delta/` (= `delta/`) and `~/smo_eval/`
(= `analysis/`, `deploy/`). After job 24998874 finishes, make this repo the single source: run from
`~/SuperMimic_reproduce` and delete the duplicates in `~/smo_eval` (owner approval needed). Until then,
mirror any change in both places.

## Which checkpoint goes on the robot

**`lr25gj5b`, final checkpoint (iteration 319k)**: run dir
`/work/hdd/bjdf/jgao15/supermimic_official/logs/SuperMimic-GenCoord-G1/2026-11-25_15-40-42`, W&B artifact
`model-lr25gj5b` latest. All deployment exports and stress tests use it.

- It is the only deployable policy: it sees 10 frames of noisy proprioception. `p97n5bvh` (LAFAN1) and
  `d3chonww` see the global simulator state (`rep_state`), which a robot cannot measure.
- It is tied for best among the lr25gj5b checkpoints. On the same 1,722 hard clips: 300k = 169 falls / return
  0.8204, 319k = 170 / 0.8203, 250k = 171 / 0.817, 200k = 193, 100k = 393. Aligned-set falls 300k 17 vs 319k
  21 is within rerun noise (4 of the 319k failures pass on a rerun).

## Glossary

- **itNk / vN**: training iteration N thousand. W&B model artifact version `vN` ≈ iteration N k (saved every 1000).
- **train set**: the 129,188 clips lr25gj5b trained on (name filter, `delta/filter_packed.py`; list in
  `results/bones_seed_filtered_manifest.json`).
- **aligned set**: our reconstruction of the paper's App. E evaluation set, 129,454 clips (SONIC name list + "box"
  + App. E physics rules, `analysis/appE_check.py`; keywords in `results/appE/`). The paper's is 129,514.
- **broad / paper set**: older name-only subsets (129,258 / 131,840) used before the App. E reconstruction.
- **norm return**: paper definition, sum of reward over the full clip / its maximum; a fall scores low.
- **fall**: training termination (pelvis height error > 0.25 m or tilt > 0.8) before the clip ends.
- **set 1 / 2 / 3**: deployment clip sets (3 + 2 clips checked 2026-11-30; set 3 = the owner's 20 real-robot test clips).

## Script map

| Task | Script |
|---|---|
| Train (LAFAN1 / BONES-SEED defaults / paper settings on H200) | `delta/train_lafan1.slurm`, `delta/train_boneseed.slurm`, `delta/train_boneseed_h200.slurm` |
| Build data | `delta/convert_lafan1.py`, `delta/pack_boneseed.py` (+ `.slurm`), `delta/filter_packed.py`, `delta/make_subset.py` |
| Evaluate (paper protocol) | `delta/eval_tracking.py` via `delta/eval_lafan1.sh` / `delta/eval_boneseed.sh`; subsets: `analysis/analyze_eval.py` |
| Failure study / videos | `delta/analyze_failures.py`, `delta/failure_rollouts.py`, `delta/failure_videos.sh`, `delta/render_rollout.py` |
| Checkpoint sweep + onset diagnosis | `analysis/build_targets.py` → `analysis/diag_job.sh` (`diag_rollouts.py`) → `analysis/analyze_diag.py` |
| Content audit of BONES-SEED | `analysis/classify_unwanted.py` (needs `seed_metadata_v004.csv` from HF) |
| Deployment export + stress | `deploy/deploy_check.py`; job wrappers `deploy/run_deploy_check.sh`, `run_set2.sh`, `set3/run_set3.sh`; latency `deploy/bench_gpu.*` |
| Pick robot motions | `deploy/select/features.py` → `pick_candidates.py`, `spins_dances.py` |

## Next steps

1. Set-4 test (7 showcase clips 21-27) is chained after the W&B test; `deploy/set4/after_set4.sh` then updates
   both motion lists and the GitHub Pages report and pushes. Check `~/smo_eval/logs/after_set4.out`.
2. Robot side: build the goal window (10 reference frames at t + 5k from `reference.npz`) and the observation
   exactly as in each clip's `deploy_contract.json`; keep end-to-end latency ≤ 20 ms. The stock mjlab/BeyondMimic
   tracking controller does not build this goal window.
3. Crate clips 10–14: chain them with pose blending at the seams (untested); no object mass was simulated, so
   start with an empty box.
4. Optional research: data-parallel training (needed for the paper's 2-GPU result), the App. E physics filter
   applied to training data, removing the unwanted content groups (`results/unwanted_groups.json`).

## Where everything lives

`~` = `/u/jgao15`. Group `/work` is over its file-count soft limit, so **new files cannot be created on
/work/nvme** (editing existing files works; /work/hdd currently still accepts new files). New outputs go to `~`.

| What | Path | Size |
|---|---|---|
| This repo (code + small results) | `~/SuperMimic_reproduce` | 0.4 MB |
| Upstream clones + venv | `/work/nvme/bjdf/jgao15/SuperMimic_official/{supermimic,mjlab_research}`, venv `/work/nvme/bjdf/jgao15/venvs/supermimic_official` | — |
| Job scripts (live copy) | `/work/nvme/bjdf/jgao15/SuperMimic_official/delta/` | — |
| Analysis / deploy scripts (live copy) + their outputs | `~/smo_eval/` | 1.4 GB |
| Packed BONES-SEED, all 142,218 clips | `/work/hdd/bjdf/jgao15/supermimic_official/data/bones_seed_packed` | 14.4 GB |
| Name-filtered training set (deleted 2026-12-04) | rebuild in ~2 min: `python delta/filter_packed.py --input .../bones_seed_packed --output <dir>` (needs a dir that accepts new files); its manifest (terms, 129,188 kept, removed names) is `results/bones_seed_filtered_manifest.json` | 13 GB |
| LAFAN1 official npz | `/work/hdd/bjdf/jgao15/supermimic_official/data/lafan1_npz` | — |
| Training run dirs (final checkpoints) | `/work/hdd/bjdf/jgao15/supermimic_official/logs/SuperMimic-GenCoord-G1/` (`2026-11-16_11-41-46` = p97n5bvh, `2026-11-18_07-27-39` = d3chonww, `2026-11-25_15-40-42` = lr25gj5b) | 380 MB |
| Sweep checkpoints of lr25gj5b | `~/smo_eval/ckpt/lr25gj5b_v{25..300}`, `/work/hdd/.../supermimic_official/ckpt/lr25gj5b_it100k`; all 19 versions also on W&B | 630 MB |
| Full eval results (per clip) | `~/smo_eval/boneseed_lr25gj5b_it{100k,319k}/results.json`, `/work/hdd/.../eval/{lafan1_p97n5bvh,boneseed_d3chonww}/` | 90 MB each |
| Deployment exports (ONNX, reference, contract, videos) | `~/smo_eval/deploy/results_it319k{,_set2}/`, `~/smo_eval/deploy/set3/{results,export}/` | — |
| **Robot motion list, quick export of set 3** (one shared `policy.onnx` + per-clip `reference.npz` / `deploy_contract.json`; use only the ONNX output `actions`) | `~/smo_eval/deploy/motion_list/` (`deploy/set3/export_quick.py`) | 40 MB |
| BONES-SEED metadata + per-clip features | `~/smo_eval/bones_meta/`, `~/smo_eval/deploy/select/features.csv` | 150 MB, 39 MB |
| Raw BONES-SEED archive + LAFAN1 CSVs (keep: the only local source for re-processing) | `/work/hdd/bjdf/jgao15/supermimic/data/raw/` (`g1.tar.gz` 23.5 GB) | 22 GB |

Deleted on 2026-12-04 at the owner's request: the two LR-patch test run dirs (2026-11-18), old setup/test logs,
the diagnosis packed subsets (`~/smo_eval/diag/{eval,diag}_packed`, rebuild with `delta/make_subset.py` from
`diag/{eval,diag}_names.txt`), the old unofficial repo's checkpoints and logs (incl. the authors' e8
checkpoint), and `bones_seed_filtered`.
| Slurm logs | `/work/hdd/bjdf/jgao15/logs/smo-*`, `~/smo_eval/logs/` | — |

Report pages (private claude.ai artifacts): final report
https://claude.ai/artifact/7HvJuL5LcQCnJtTqmYDfVm, deployment check
https://claude.ai/artifact/BqaDY4Eo3cQrDd6Aspui4b, failure analysis
https://claude.ai/artifact/Fxjin5o1vXc84YNwo2MAi9, first reproduction verdict
https://claude.ai/artifact/B8yjsZvea2ZDMhXgF9ypTb.

## How to run things

```bash
export UV_CACHE_DIR=/work/hdd/bjdf/jgao15/.uv-cache UV_PYTHON_INSTALL_DIR=/work/nvme/bjdf/jgao15/.uv-python
export UV_PROJECT_ENVIRONMENT=/work/nvme/bjdf/jgao15/venvs/supermimic_official UV_LINK_MODE=copy
export WANDB_BASE_URL=https://api.forge.coreweave.com     # the stored W&B key is for this host
unset PYTHONPATH
```

- Installs (`uv sync`) on the login node only. In jobs set `UV_NO_SYNC=1` and call `$UV_PROJECT_ENVIRONMENT/bin/python`.
- Account `bjdf-delta-gpu` only. Jobs ≤ 1 h: detached `srun` on `gpuA40x4-interactive,gpuA100x4-interactive`
  (QOS: 1 interactive job per user). Longer: `sbatch` on `gpuA100x4` / `gpuA40x4`.
- Training cannot resume (only the world model warm-starts); size `--time` to fit one run. The runner writes
  `logs/<task>/<timestamp>/` relative to the working directory.
- Evaluation: `delta/eval_boneseed.sh` / `delta/eval_lafan1.sh` (wrap `eval_tracking.py`), then
  `analysis/analyze_eval.py results.json` for the subsets.
- Deployment check: `deploy/run_deploy_check.sh` pattern: `make_subset.py` → `deploy_check.py --mode onnx`
  → `render_rollout.py` → `deploy_check.py --mode stress --condition …`.

## Data license rules for this public repo (BONES-SEED, read 2026-12-04)

- **Never commit BONES-SEED motion data**, in any form or amount: no `.npz`/`.npy`/`.csv` motions, no
  `reference.npz`, no metadata text such as the clip descriptions (license section 6, "any portion"). Clip names,
  counts and our own evaluation numbers are fine.
- A released model must not contain extractable data. The mjlab deploy ONNX (`deploy_check.py --mode onnx`) bakes a
  whole clip in, so only publish policy-only graphs made by `deploy/set3/publish_motion_list.py`.
- Keep the attribution text of README "Data license and attribution" in any release, paper or demo page
  ("Training data includes Motion Data by Bones Studio", link to https://bones.studio/).
- Use is non-commercial academic research; no use in hazardous environments requiring fail-safe performance.
- `.gitignore` blocks `*.npz`, `*.npy`, `*.onnx`, `*.pt` except `deploy/motion_list/policy.onnx` and the final
  checkpoint in `checkpoints/lr25gj5b_it319k/` (weights + normalizer stats only, checked 2026-12-04). Before every push,
  grep the tree for the owner's e-mail and W&B entity (patterns in the local CLAUDE.md, not in git) and check that
  no data file is staged.

## Pitfalls we hit

- `mjviser 0.0.17` pulls MuJoCo 4 into the MuJoCo 3 tree on the old upstream commit (pin `mjviser<0.0.17` there).
- Re-recording CUDA graphs after an LR change needs `_capture_stream_and_pool.cache_clear()` (in our patch).
- The upgrade to MuJoCo 4 + ankle tendons changed the physics; old checkpoints still score the same.
- About 10% of some BONES-SEED walking clips (e.g. `walk_backward_loop`, `jump_ff_360`) have a static root:
  the label says walk/jump but the pelvis never moves. Filter by path length.
- Training logs are 250–400 MB of benign MuJoCo-Warp "iterations limit reached" warnings; filter with `grep -v`.
- A job that dies in seconds with exit `0:53` and no output is a node prolog failure; resubmit.
