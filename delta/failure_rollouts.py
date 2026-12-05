"""Record policy rollouts for failure videos: like eval_tracking.py (benchmark protocol: start at frame 0,
deterministic actor, nominal physics, no noise), but the anchor terminations are DISARMED — they are still
evaluated every step to log the first failure step, and the simulation keeps running for --post seconds after
it so the video shows what the robot does after it lost the motion.

  python delta/failure_rollouts.py --wandb-path <entity>/supermimic/<run> --ckpt-dir <dir> \
      --motion-file <small packed dir> --out rollouts.npz [--post 3]
"""

from __future__ import annotations

import argparse
import os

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
p.add_argument("--wandb-path", required=True)
p.add_argument("--ckpt-dir", required=True)
p.add_argument("--motion-file", required=True, help="small packed dir (delta/make_subset.py)")
p.add_argument("--out", required=True)
p.add_argument("--post", type=float, default=3.0, help="seconds simulated after the first failure")
args = p.parse_args()

configure_torch_backends()
device = "cuda:0"
import wandb  # noqa: E402

run = wandb.Api().run(args.wandb_path)
runner_cfg = load_runner_cfg(run.config)
check_representation_matches(args.task, runner_cfg.representation)

n_clips = len(np.load(os.path.join(args.motion_file, "motion_ends.npy")))
env_cfg = load_env_cfg(args.task, play=True)
env_cfg.observations["actor"].enable_corruption = False
ev = env_cfg.events
if "foot_friction" in ev:
  ev["foot_friction"].params["ranges"] = (1.0, 1.0)
if "base_com" in ev:
  ev["base_com"].params["ranges"] = {k: (0.0, 0.0) for k in ev["base_com"].params["ranges"]}
if "encoder_bias" in ev:
  ev["encoder_bias"].params["bias_range"] = (0.0, 0.0)
cmd_cfg = env_cfg.commands["motion"]
cmd_cfg.motion_file = args.motion_file
cmd_cfg.sampling_mode = "start"
cmd_cfg.joint_position_range = (0.0, 0.0)
env_cfg.scene.num_envs = n_clips

# Disarm the failure terminations but remember when they would have fired.
FAIL_TERMS = [n for n in ("anchor_pos", "anchor_ori") if n in env_cfg.terminations]
hits: dict[str, torch.Tensor] = {}
for tn in FAIL_TERMS:
  tcfg = env_cfg.terminations[tn]

  def _wrapped(env, _orig=tcfg.func, _tn=tn, **kw):
    hit = _orig(env, **kw)
    hits[_tn] = hit.clone()
    return torch.zeros_like(hit)

  tcfg.func = _wrapped
print(f"[rollouts] {n_clips} clips, disarmed terminations {FAIL_TERMS}", flush=True)

env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
base = env.unwrapped
cmd = base.command_manager.get_term("motion")
motion, robot = cmd.motion, cmd.robot
ends = motion.motion_ends
starts = torch.cat([torch.zeros(1, dtype=torch.long, device=device), ends[:-1]])
names = list(motion.motion_names)

wm = build_world_model(runner_cfg, env, device)
wm.load_bundle(torch.load(os.path.join(args.ckpt_dir, "world_model.pt"), map_location=device))
wm.dynamics.eval()
rep = wm.representation
actor = build_actor(runner_cfg, wm, device)
actor.load_state_dict(torch.load(os.path.join(args.ckpt_dir, "actor.pt"), map_location=device))
actor.eval()
actor.set_slot_mix({"motion": 1.0})
proprio = rep.actor_obs_mode == "proprio"
H = actor.history_length

env.reset()
for e in range(n_clips):
  cmd.reset_to_frame(torch.tensor([e], device=device), int(starts[e]))
base.scene.write_data_to_sim()
base.sim.forward()
base.sim.sense()
cmd.update_relative_body_poses()
base.observation_manager.compute(update_history=True)
sim_ctx = wm.sim_context.read(base)

max_len = int((ends - starts).max())
robot_q = np.zeros((n_clips, max_len, 36), np.float32)
ref_q = np.zeros((n_clips, max_len, 36), np.float32)
z_err = np.zeros((n_clips, max_len), np.float32)
fail_step = np.full(n_clips, -1)
fail_term = [""] * n_clips
lengths = np.zeros(n_clips, int)
active = np.ones(n_clips, bool)
post = int(args.post / base.step_dt)
history = None
step = 0
with torch.no_grad():
  while active.any():
    obs = env.get_observations()
    rep_state = rep.represent(obs["full_state"])
    sensor = rep.compute_actor_sensor(rep_state, sim_ctx, sim_actor_obs=obs["actor"] if proprio else None)
    history = sensor.unsqueeze(1).repeat(1, H, 1) if history is None else torch.cat(
      [history[:, 1:], sensor.unsqueeze(1)], dim=1)
    actions = actor(build_actor_obs_td({"motion": extract_actor_goal(obs["goal"])}, history))

    t = cmd.time_steps
    rq = torch.cat([robot.data.root_link_pos_w - base.scene.env_origins, robot.data.root_link_quat_w,
                    robot.data.joint_pos], dim=-1).cpu().numpy()
    fq = torch.cat([motion.root_pos_w[t], motion.root_quat_w[t], motion.joint_pos[t]], dim=-1).cpu().numpy()
    for e in np.nonzero(active)[0]:
      robot_q[e, step], ref_q[e, step] = rq[e], fq[e]
      z_err[e, step] = rq[e, 2] - fq[e, 2]
      lengths[e] = step + 1

    _, _, dones, _ = env.step(actions)
    step += 1
    for tn, h in hits.items():
      for e in torch.nonzero(h).squeeze(-1).tolist():
        if active[e] and fail_step[e] < 0:
          fail_step[e], fail_term[e] = step, tn
    d = dones.bool().cpu().numpy()
    for e in np.nonzero(active)[0]:
      if d[e] or (fail_step[e] >= 0 and step >= fail_step[e] + post) or step >= max_len:
        active[e] = False
    if step % 250 == 0:
      print(f"[rollouts] step {step}, active {active.sum()}, failed {np.sum(fail_step >= 0)}", flush=True)

for e in range(n_clips):
  fs = f"FAIL at {fail_step[e] * base.step_dt:.2f} s ({fail_term[e]})" if fail_step[e] >= 0 else "no failure"
  print(f"  {names[e]:50s} {fs}", flush=True)
np.savez_compressed(args.out, names=np.array(names), robot_qpos=robot_q, ref_qpos=ref_q, lengths=lengths,
                    fail_step=fail_step, fail_term=np.array(fail_term), z_err=z_err)
print(f"[rollouts] -> {args.out}")
env.close()
