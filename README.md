# SuperMimic_reproduce: SuperMimic on NCSA Delta, from reproduction to G1 deployment prep

Scripts and result summaries from running the official SuperMimic code (Liao et al., CoRL 2026,
arXiv:2610.28480) on NCSA Delta, Nov–Dec 2026. Train a humanoid motion-tracking policy with a world model,
evaluate it on LAFAN1 and BONES-SEED with the paper's protocol, analyse the failures, and prepare the policy
for a real Unitree G1 (ONNX export, sim-to-real stress tests, motion selection).

This repository holds only our own code. The upstream code is not vendored; see [Setup](#setup).

## Results

| Benchmark | Paper | Ours |
|---|---|---|
| LAFAN1, 40 clips, normalized return | 0.82 after 1.2 h on 1×H100 | **0.870**, 1/40 falls (run `p97n5bvh`, 34k it, 3.7 h on 1×A40, default config) |
| BONES-SEED, filtered set, falls | 25 after 3 h on 1×H100; 0 after 9.8 h on 2×H100 | **21** after 9.8 h on 1×H200 (run `lr25gj5b`, 319k it, paper settings); 164 at ~3 h |
| BONES-SEED, return | > 0.90 | 0.963 on our 129,188-clip training set |
| Real-G1 readiness (sim) | — | 20 test motions, set 3 ([report with videos](https://jiajun-gao.github.io/SuperMimic_reproduce/set3_report/)): ONNX export matches PyTorch (action diff ≤ 0.008); **0 falls in 12,800 runs** under training DR, sensor noise, pushes and +20 ms latency; +40 ms latency: 182/2,560 falls; 7 more high-impact clips (group 06: jump turns, high jump, spin dance, jump shot, ball throws) are in testing (set 4) |

Notes:
- "Filtered set" = our reconstruction of the paper's App. E filters (names + physics checks): 129,454 clips vs
  the paper's 129,514. The exact list is not published.
- The released code has no multi-GPU training, so the 2-GPU 0-fall result cannot be reproduced as released.
  Our 1-GPU run reaches the paper's 3-hour fall count only at 200–250k iterations (checkpoint sweep:
  25k ≥139, 50k 112, 100k 164, 150k 48, 200k 27, 250k 18, 300k 17, 319k 21 falls).
- Most remaining failures start at takeoff of jumps (the robot leaves the ground too slowly), then
  getting up from the floor and hand-support phases. Some failures are data defects (kneeling clips that
  start with the shins under the floor, floating feet, a 1.85 m start height), which the App. E filter
  removes. Handstands, first suspected infeasible, all pass at 319k.
- Only `lr25gj5b` is deployable: it uses proprioceptive history (10 noisy frames). The LAFAN1 and first
  BONES-SEED runs use the default `rep_state` actor input (global state), which a real robot cannot measure.

## Runs (W&B project `supermimic`)

| Run | Data | Config | Hardware, length | Use |
|---|---|---|---|---|
| `p97n5bvh` | LAFAN1, 40 clips | official defaults | 1×A40, 4 h (34k it) | LAFAN1 result |
| `d3chonww` | BONES-SEED, 142,218 clips, unfiltered | official defaults | 1×A40, 8 h (68k it) | first BONES-SEED result, failure study |
| `lr25gj5b` | BONES-SEED, 129,188 clips (name filter) | paper Table A.5: proprio actor, history 10, cosine LR over 250k | 1×H200, 9 h 46 min (320k it) | headline result, deployment |

`p97n5bvh` and `d3chonww` ran on upstream `supermimic@abc124c` + `mjlab_research@dd51a9f` (MuJoCo 3.16);
`lr25gj5b` on `supermimic@deaf759` + `mjlab_research@6ea3e57` (MuJoCo 4.0.1, G1 ankle tendons).
Re-evaluating `d3chonww` on the new simulator reproduced its old score (return 0.945 both).

## Layout

| Path | What |
|---|---|
| `delta/` | Slurm jobs and data tools: LAFAN1 conversion, BONES-SEED packing and filtering, training (`train_*.slurm`), evaluation (`eval_tracking.py` = paper App. F.1 protocol), failure rollouts and videos |
| `analysis/` | BONES-SEED subsets and App. E feasibility check, checkpoint sweep and failure-onset diagnosis, training curves, metadata-based content audit |
| `deploy/` | `deploy_check.py`: ONNX export + closed loop from onnxruntime with a numpy observation builder, and stress tests (DR, noise, latency, pushes). `select/`: motion candidate selection for the real robot. `set3/`: the 20-clip real-robot test set. `page/`: report page source |
| `deploy/motion_list/` | **The 27 real-G1 test motions** in 6 groups (walk & jog, balance & squat, crate carry, spin & dance, airborne, high-impact showcase): policy-only `policy.onnx` (input `obs`, output `actions`), one `deploy_contract.json` per clip, `manifest.csv` with each clip's stress-test results. The motion references (`reference.npz`) are not included (BONES-SEED license); regenerate them with `deploy/set3/export_quick.py --refs-only` |
| `docs/` | GitHub Pages site: `set3_report/` = the 20-motion test report with simulation videos |
| `checkpoints/lr25gj5b_it319k/` | **The final checkpoint** used on the robot (`actor.pt`, `world_model.pt`, `critic.pt`, 79 MB) with a model card |
| `HANDOFF.md` | Current status, where every file lives on Delta, next steps, and a start guide for whoever takes over |
| `upstream/` | The official code as submodules: `supermimic` @ deaf759, `mjlab_research` @ 6ea3e57 (siblings) |
| `patches/` | Our only change to upstream code: an LR schedule (cosine/linear) for the SuperMimic runner, for both upstream versions used |
| `results/` | Small JSON/CSV summaries behind the numbers above (no checkpoints, rollouts or videos) |

## Setup

The official code is included as two git submodules under `upstream/`, pinned to the exact commits our
results used: `upstream/supermimic` @ `deaf759` and `upstream/mjlab_research` @ `6ea3e57`.

```bash
git clone --recursive https://github.com/jiajun-gao/SuperMimic_reproduce.git
cd SuperMimic_reproduce
git -C upstream/supermimic apply ../../patches/supermimic_deaf759_lr-schedule.patch   # our LR schedule
cd upstream/supermimic && uv sync --locked     # Python 3.13, torch 2.15 + CUDA 13, mujoco-core 4.0.1
```

Upstream force-pushes now and then. `deaf759` is still on supermimic `main`, but mjlab_research was rebased
after we pinned `6ea3e57`; GitHub still serves it by hash, which can stop at any time. If
`git submodule update` cannot fetch it, use the rebased upstream commit `4524fe2` (same change on a newer mjlab,
not what our numbers were produced with).

The two submodules must stay siblings (`supermimic/pyproject.toml` uses `../mjlab_research`). Training needs a W&B
login; checkpoints are stored as W&B artifacts. Before running any script:

```bash
export WANDB_ENTITY=<your W&B entity>          # scripts load runs as $WANDB_ENTITY/supermimic/<run id>
export WANDB_BASE_URL=<your W&B host>          # only if not api.wandb.ai
```

and replace `you@example.edu` in the `--mail-user` lines. Without access to our (private) W&B runs, use the
published checkpoint with `--run-config checkpoints/lr25gj5b_it319k/run_config.json --ckpt-dir
checkpoints/lr25gj5b_it319k` in `delta/eval_tracking.py` and `deploy/deploy_check.py`. Scripts carry absolute Delta paths
(`/work/hdd/bjdf/jgao15/...`, `~/smo_eval/...`) and the `bjdf-delta-gpu` account; edit them for another site.
The W&B runs named below are private to the original account.

Data: LAFAN1 G1 retargets (40 CSV, 30 fps) → `delta/convert_lafan1.py`; BONES-SEED G1 (`bones-studio/seed`
on Hugging Face, gated, 142,220 CSV at 120 fps) → 50 Hz npz → `delta/pack_boneseed.py` →
`delta/filter_packed.py`. Packed BONES-SEED is 14.4 GB in 11 files.

## Paper protocol used for evaluation

Each clip once from frame 0, deterministic actor, friction 1.0, no randomization or observation noise. A fall
is the training termination (pelvis height error > 0.25 m or tilt > 0.8). Normalized return = sum of per-step
reward over the full clip divided by its maximum, so early termination scores low.

## Data license and attribution

Training data includes Motion Data by Bones Studio (https://bones.studio/). Use of the underlying dataset is
subject to the BONES Motion Capture Dataset License Agreement (https://bones.studio/info/seed-license).

This repository contains no BONES-SEED or LAFAN1 motion data, only code, clip names, our own evaluation numbers
and a trained policy from which the data cannot be extracted. Get the data from the official sources under their
licenses: BONES-SEED (`bones-studio/seed` on Hugging Face, gated) and the LAFAN1 G1 retargets.

## Credits

SuperMimic and mjlab_research: HybridRobotics (Apache-2.0). `delta/render_rollout.py` started from
github.com/CuboiLeo/SuperMimic-Reproduced. LAFAN1: Ubisoft La Forge.
