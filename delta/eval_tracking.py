"""Tracking benchmark for an official SuperMimic policy (paper Appendix F.1 protocol, as in the
unofficial reproduction's `src/supermimic/eval/benchmark.py`, so the numbers are comparable):

* every clip is played once from its first frame in MuJoCo-Warp physics, deterministic actor;
* no observation noise / corruption, no reset noise, no push, nominal physics
  (foot friction 1.0, CoM offset 0, encoder bias 0);
* a clip FAILS if a training termination (pelvis height error > 0.25 m, pelvis tilt) fires
  before the clip ends; reaching the clip end is a success;
* normalized return (PAPER definition, §4 "Normalized return, return for short, is the undiscounted
  sum of the per-step reward over the full episode, divided by the largest value this sum can take.
  A policy that terminates early therefore scores low.") = sum of per-step rewards /
  (max step reward * full clip steps), max step reward = dt * (0.5 + 0.5 + 1 + 1 + 1 + 1) = 0.1.
  `norm_return_survived` divides by the steps actually survived instead — the unofficial
  reproduction's definition (its 0.591), kept for comparison. `track_return` = paper definition
  without the penalty terms.
* LAFAN1 paper target (§4.1, Fig. 4a): "SuperMimic reaches a return of 0.82 in evaluation within
  1.2 h on one GPU" (H100), scored on all 40 clips.

Clips are queued over at most --num-envs environments (env e plays clips e, e+N, ...), so this
also works for the 142k-clip BONES-SEED packed directory.

  python delta/eval_tracking.py --run-config checkpoints/lr25gj5b_it319k/run_config.json \
      --ckpt-dir checkpoints/lr25gj5b_it319k \
      --motion-file '<glob of npz | packed dir>' --out results.json [--save-rollouts r.npz]

  With W&B access instead: --wandb-path <entity>/supermimic/<run_id> [--ckpt-dir <dir>] (default: latest artifact).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import mjlab.tasks  # noqa: F401
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.representations import extract_actor_goal
from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td

p = argparse.ArgumentParser()
p.add_argument("--task", default="SuperMimic-GenCoord-G1")
src_cfg = p.add_mutually_exclusive_group(required=True)
src_cfg.add_argument("--wandb-path", help="entity/project/run_id (runner cfg + default checkpoint from W&B)")
src_cfg.add_argument("--run-config", help="exported run config JSON (e.g. checkpoints/<run>/run_config.json); "
                     "no W&B access needed, requires --ckpt-dir")
p.add_argument("--ckpt-dir", default=None, help="dir with actor.pt + world_model.pt; default: W&B latest")
p.add_argument("--motion-file", required=True)
p.add_argument("--num-envs", type=int, default=1024)
p.add_argument("--out", required=True)
p.add_argument("--save-rollouts", default=None, help="npz of robot/ref qpos (small datasets only)")
args = p.parse_args()

configure_torch_backends()
device = "cuda:0" if torch.cuda.is_available() else "cpu"
t_start = time.time()

# ---- runner cfg + checkpoint ------------------------------------------------------------
if args.run_config:
  if args.ckpt_dir is None:
    p.error("--run-config needs --ckpt-dir")
  exported = json.load(open(os.path.expanduser(args.run_config)))
  runner_cfg = load_runner_cfg(exported)
  run_label, run_name = exported.get("run_id", args.run_config), exported.get("run_name", "")
  ckpt_dir = os.path.expanduser(args.ckpt_dir)
else:
  import wandb  # noqa: E402

  run = wandb.Api().run(args.wandb_path)
  runner_cfg = load_runner_cfg(run.config)
  run_label, run_name = args.wandb_path, run.name
  if args.ckpt_dir is None:
    from supermimic.utils.wandb_artifacts import download_model_dir

    ckpt_dir = str(download_model_dir(run))
  else:
    ckpt_dir = os.path.expanduser(args.ckpt_dir)
check_representation_matches(args.task, runner_cfg.representation)
print(f"[eval] run {run_label} ({run_name}), checkpoint {ckpt_dir}", flush=True)

# ---- motions ----------------------------------------------------------------------------
src = os.path.expanduser(args.motion_file)
if os.path.isdir(src):
  motion_file: str | list[str] = src
else:
  files = sorted(glob.glob(src)) if any(c in src for c in "*?[]") else [src]
  if not files:
    raise SystemExit(f"no motion files match {src}")
  motion_file = files

# ---- env: play mode + benchmark overrides -----------------------------------------------
env_cfg = load_env_cfg(args.task, play=True)  # no corruption/push/RSI noise, infinite episode
env_cfg.observations["actor"].enable_corruption = False
ev = env_cfg.events
if "foot_friction" in ev:
  ev["foot_friction"].params["ranges"] = (1.0, 1.0)
if "base_com" in ev:
  ev["base_com"].params["ranges"] = {k: (0.0, 0.0) for k in ev["base_com"].params["ranges"]}
if "encoder_bias" in ev:
  ev["encoder_bias"].params["bias_range"] = (0.0, 0.0)
cmd_cfg = env_cfg.commands["motion"]
cmd_cfg.motion_file = motion_file
cmd_cfg.sampling_mode = "start"
cmd_cfg.joint_position_range = (0.0, 0.0)

# Clip count is needed for num_envs; read it cheaply.
if isinstance(motion_file, str):
  n_clips = len(np.load(os.path.join(motion_file, "motion_ends.npy")))
else:
  n_clips = len(motion_file)
num_envs = min(args.num_envs, n_clips)
env_cfg.scene.num_envs = num_envs

env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
base = env.unwrapped
cmd = base.command_manager.get_term("motion")
motion = cmd.motion
robot = cmd.robot
ends = motion.motion_ends
starts = torch.cat([torch.zeros(1, dtype=torch.long, device=device), ends[:-1]])
names = motion.motion_names
assert len(ends) == n_clips

# ---- world model (representation, sim ctx) + actor --------------------------------------
wm = build_world_model(runner_cfg, env, device)
wm.load_bundle(torch.load(os.path.join(ckpt_dir, "world_model.pt"), map_location=device))
wm.dynamics.eval()
rep = wm.representation
actor = build_actor(runner_cfg, wm, device)
actor.load_state_dict(torch.load(os.path.join(ckpt_dir, "actor.pt"), map_location=device))
actor.eval()
actor.set_slot_mix({"motion": 1.0})
proprio = rep.actor_obs_mode == "proprio"
H = actor.history_length

dt = base.step_dt
rm = base.reward_manager
term_names = list(rm.active_terms)
weights = torch.tensor([rm.get_term_cfg(n).weight for n in term_names], device=device)
pos_mask = weights > 0
max_r = float(weights[pos_mask].sum()) * dt
tm = base.termination_manager
print(f"[eval] {n_clips} clips on {num_envs} envs | dt {dt} | max step reward {max_r:.4f} | "
      f"terms {term_names}", flush=True)


def place(env_ids: list[int], clip_ids: list[int]) -> None:
  """Teleport envs to the first frame of their clips (exact reference state, no noise)."""
  for e, c in zip(env_ids, clip_ids, strict=True):
    cmd.reset_to_frame(torch.tensor([e], device=device), int(starts[c]))
  base.scene.write_data_to_sim()
  base.sim.forward()
  base.sim.sense()
  cmd.update_relative_body_poses()
  base.observation_manager.compute(update_history=True)


env.reset()
current = torch.arange(num_envs, device=device)  # clip index each env is playing
place(list(range(num_envs)), current.tolist())
sim_ctx = wm.sim_context.read(base)

active = torch.ones(num_envs, dtype=torch.bool, device=device)
ret = torch.zeros(num_envs, device=device)
term_sum = torch.zeros(num_envs, len(term_names), device=device)
steps = torch.zeros(num_envs, dtype=torch.long, device=device)
history = None
results: dict[int, dict] = {}
next_clip = num_envs

save = args.save_rollouts is not None
if save:
  max_len = int((ends - starts).max())
  robot_q = np.zeros((n_clips, max_len, 36), np.float32)
  ref_q = np.zeros((n_clips, max_len, 36), np.float32)

with torch.no_grad():
  while len(results) < n_clips:
    obs = env.get_observations()
    full = obs["full_state"]
    rep_state = rep.represent(full)
    sensor = rep.compute_actor_sensor(rep_state, sim_ctx, sim_actor_obs=obs["actor"] if proprio else None)
    if history is None:
      history = sensor.unsqueeze(1).repeat(1, H, 1)
    else:
      history = torch.cat([history[:, 1:], sensor.unsqueeze(1)], dim=1)
    actor_goal = extract_actor_goal(obs["goal"])
    actions = actor(build_actor_obs_td({"motion": actor_goal}, history))

    if save:
      t_idx = steps.cpu().numpy()
      t = cmd.time_steps
      rq = torch.cat([robot.data.root_link_pos_w - base.scene.env_origins, robot.data.root_link_quat_w,
                      robot.data.joint_pos], dim=-1).cpu().numpy()
      fq = torch.cat([motion.root_pos_w[t], motion.root_quat_w[t], motion.joint_pos[t]], dim=-1).cpu().numpy()
      for e in torch.nonzero(active).squeeze(-1).tolist():
        c = int(current[e])
        if t_idx[e] < robot_q.shape[1]:
          robot_q[c, t_idx[e]] = rq[e]
          ref_q[c, t_idx[e]] = fq[e]

    _, rew, dones, _ = env.step(actions)
    ret += rew * active
    term_sum += rm.term_rewards * active[:, None]
    steps += active.long()

    done = dones.bool() & active
    if done.any():
      failed_now = tm.terminated
      ids = torch.nonzero(done).squeeze(-1).tolist()
      new_env, new_clip = [], []
      for e in ids:
        c = int(current[e])
        st = int(steps[e])
        ts = term_sum[e]
        full = max(int(ends[c] - starts[c]) - 1, 1)  # control steps from first to last frame
        results[c] = {
          "name": names[c],
          "frames": int(ends[c] - starts[c]),
          "full_steps": full,
          "steps": st,
          "failed": bool(failed_now[e]),
          "norm_return": float(ret[e]) / (max_r * full),
          "norm_return_survived": float(ret[e]) / (max_r * max(st, 1)),
          "track_return": float(ts[pos_mask].sum()) / (max_r * full),
          "terms": {n: float(ts[i]) / max(st, 1) / dt for i, n in enumerate(term_names)},
        }
        if next_clip < n_clips:
          current[e] = next_clip
          next_clip += 1
          new_env.append(e)
          new_clip.append(int(current[e]))
        else:
          active[e] = False
        ret[e] = 0.0
        term_sum[e] = 0.0
        steps[e] = 0
      if new_env:
        place(new_env, new_clip)
        idx = torch.tensor(new_env, device=device)
        # Fresh history for re-placed envs (same as the training reset padding: the new clip's
        # first sensor frame repeated H times). Proprio mode: the env's own actor obs (noise-free).
        o = env.get_observations()
        history[idx] = rep.compute_actor_sensor(
          rep.represent(o["full_state"][idx]), sim_ctx[idx],
          sim_actor_obs=o["actor"][idx] if proprio else None,
        ).unsqueeze(1).repeat(1, H, 1)
      if len(results) % max(1, n_clips // 20) == 0 or len(results) == n_clips:
        print(f"[eval]   {len(results)}/{n_clips} clips ({time.time() - t_start:.0f} s)", flush=True)

res = [results[i] for i in range(n_clips)]
tot = sum(r["steps"] for r in res)
summary = {
  "run": run_label,
  "checkpoint": ckpt_dir,
  "motion_file": args.motion_file,
  "clips": n_clips,
  "failed": sum(r["failed"] for r in res),
  # Paper definition: per-clip mean, and pooled over the whole set (Σ return / Σ max return).
  "mean_norm_return": float(np.mean([r["norm_return"] for r in res])),
  "pooled_norm_return": sum(r["norm_return"] * r["full_steps"] for r in res)
  / max(sum(r["full_steps"] for r in res), 1),
  # Unofficial reproduction's definition (divides by survived steps), for comparison with 0.591.
  "mean_norm_return_survived": float(np.mean([r["norm_return_survived"] for r in res])),
  "mean_track_return": float(np.mean([r["track_return"] for r in res])),
  "terms_per_step": {n: sum(r["terms"][n] * r["steps"] for r in res) / max(tot, 1) for n in term_names},
  "eval_seconds": time.time() - t_start,
}
os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
with open(args.out, "w") as fh:
  json.dump({"summary": summary, "clips": res}, fh, indent=1)
print(json.dumps(summary, indent=1), flush=True)
worst = sorted(res, key=lambda r: r["norm_return"])[: min(10, n_clips)]
print("[eval] worst clips:")
for r in worst:
  print(f"  {r['name']:40s} ret {r['norm_return']:.3f} steps {r['steps']}/{r['frames']}"
        f"{'  FAIL' if r['failed'] else ''}")
if save:
  lengths = np.array([r["steps"] for r in res])
  np.savez_compressed(args.save_rollouts, names=np.array(names), robot_qpos=robot_q, ref_qpos=ref_q,
                      lengths=lengths, norm_return=np.array([r["norm_return"] for r in res]))
  print(f"[eval] rollouts -> {args.save_rollouts}")
env.close()
