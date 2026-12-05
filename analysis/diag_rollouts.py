"""Failure diagnosis rollouts (steps 2 + 3b of the 2026-11-26 plan), one checkpoint, a small packed clip subset.

Benchmark protocol like eval_tracking.py (frame 0, deterministic actor, nominal physics, no noise), but the anchor
terminations are DISARMED (logged, sim continues --post s after the first failure), and per step we record:
  * robot / reference qpos (for videos + CPU contact analysis), pelvis height + vertical velocity (robot, ref);
  * the simulator full state s_t and the (clipped) action a_t actually applied.
Afterwards, for EVERY start step t0 the world model is rolled out open-loop for K=8 steps from the true sim state
s_t0 with the same actions a_t0..a_t0+7, and compared to the simulator states s_t0+1..s_t0+8:
  wm_err[clip, t0, k, m], m = (root height |dz| [m], root pos ||dp|| [m], tilt |d g_z|, joint pos RMSE [rad],
                               joint vel RMSE [rad/s], root lin vel ||dv|| [m/s]).

  python diag_rollouts.py --wandb-path <entity>/supermimic/<run> --ckpt-dir <dir> --motion-file <packed subset> \
      --out diag.npz [--post 2] [--k 8]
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
p.add_argument("--motion-file", required=True)
p.add_argument("--out", required=True)
p.add_argument("--post", type=float, default=2.0, help="seconds simulated after the first failure")
p.add_argument("--k", type=int, default=8, help="world-model open-loop horizon")
p.add_argument("--device", default="cuda:0")
p.add_argument("--max-steps", type=int, default=0, help="debug: stop the rollout after this many steps")
args = p.parse_args()

configure_torch_backends()
device = args.device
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

FAIL_TERMS = [n for n in ("anchor_pos", "anchor_ori") if n in env_cfg.terminations]
hits: dict[str, torch.Tensor] = {}
for tn in FAIL_TERMS:
  tcfg = env_cfg.terminations[tn]

  def _wrapped(env, _orig=tcfg.func, _tn=tn, **kw):
    hit = _orig(env, **kw)
    hits[_tn] = hit.clone()
    return torch.zeros_like(hit)

  tcfg.func = _wrapped

env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
base = env.unwrapped
cmd = base.command_manager.get_term("motion")
motion, robot = cmd.motion, cmd.robot
ends = motion.motion_ends
starts = torch.cat([torch.zeros(1, dtype=torch.long, device=device), ends[:-1]])
names = list(motion.motion_names)
clip_val = getattr(env, "clip_actions", None)

wm = build_world_model(runner_cfg, env, device)
wm.load_bundle(torch.load(os.path.join(args.ckpt_dir, "world_model.pt"), map_location=device))
wm.dynamics.eval()
rep = wm.representation
dyn = wm.dynamics
actor = build_actor(runner_cfg, wm, device)
actor.load_state_dict(torch.load(os.path.join(args.ckpt_dir, "actor.pt"), map_location=device))
actor.eval()
actor.set_slot_mix({"motion": 1.0})
proprio = rep.actor_obs_mode == "proprio"
H = actor.history_length
N = rep.num_joints
print(f"[diag] {n_clips} clips | disarmed {FAIL_TERMS} | clip_actions {clip_val} | H {H} | joints {N}", flush=True)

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
post = int(args.post / base.step_dt)
T_cap = min(max_len, args.max_steps) if args.max_steps else max_len
robot_q = np.zeros((n_clips, T_cap, 36), np.float32)
ref_q = np.zeros((n_clips, T_cap, 36), np.float32)
vz = np.zeros((n_clips, T_cap, 2), np.float32)  # robot, ref vertical root velocity
full = np.zeros((n_clips, T_cap + 1, rep.full_state_dim), np.float32)
acts = np.zeros((n_clips, T_cap, N), np.float32)
fail_step = np.full(n_clips, -1)
fail_term = [""] * n_clips
lengths = np.zeros(n_clips, int)
active = np.ones(n_clips, bool)
history = None
step = 0
with torch.no_grad():
  while active.any() and step < T_cap:
    obs = env.get_observations()
    fs = obs["full_state"]
    rep_state = rep.represent(fs)
    sensor = rep.compute_actor_sensor(rep_state, sim_ctx, sim_actor_obs=obs["actor"] if proprio else None)
    history = sensor.unsqueeze(1).repeat(1, H, 1) if history is None else torch.cat(
      [history[:, 1:], sensor.unsqueeze(1)], dim=1)
    actions = actor(build_actor_obs_td({"motion": extract_actor_goal(obs["goal"])}, history))
    applied = actions.clamp(-clip_val, clip_val) if clip_val is not None else actions

    t = cmd.time_steps
    rq = torch.cat([robot.data.root_link_pos_w - base.scene.env_origins, robot.data.root_link_quat_w,
                    robot.data.joint_pos], dim=-1).cpu().numpy()
    fq = torch.cat([motion.root_pos_w[t], motion.root_quat_w[t], motion.joint_pos[t]], dim=-1).cpu().numpy()
    v = torch.stack([robot.data.root_link_lin_vel_w[:, 2], motion.root_lin_vel_w[t][:, 2]], -1).cpu().numpy()
    fs_np, a_np = fs.cpu().numpy(), applied.cpu().numpy()
    for e in np.nonzero(active)[0]:
      robot_q[e, step], ref_q[e, step], vz[e, step] = rq[e], fq[e], v[e]
      full[e, step], acts[e, step] = fs_np[e], a_np[e]
      lengths[e] = step + 1

    _, _, dones, _ = env.step(actions)
    step += 1
    nfs = env.get_observations()["full_state"].cpu().numpy()
    for e in np.nonzero(active)[0]:
      full[e, step] = nfs[e]  # state after the last recorded action (truth for the last WM step)
    for tn, h in hits.items():
      for e in torch.nonzero(h).squeeze(-1).tolist():
        if active[e] and fail_step[e] < 0:
          fail_step[e], fail_term[e] = step, tn
    d = dones.bool().cpu().numpy()
    for e in np.nonzero(active)[0]:
      if d[e] or (fail_step[e] >= 0 and step >= fail_step[e] + post):
        active[e] = False
    if step % 500 == 0:
      print(f"[diag] step {step}, active {active.sum()}, failed {np.sum(fail_step >= 0)}", flush=True)

# ---- world model vs simulator, open loop from every t0 ------------------------------------
K = args.k
M = 6
wm_err = np.full((n_clips, T_cap, K, M), np.nan, np.float16)
ctx_all = sim_ctx.detach()
with torch.no_grad():
  for e in range(n_clips):
    L = int(lengths[e])
    if L <= K + 1:
      continue
    # truth up to full[e, L-1] only: full[e, L] may already be an auto-reset state at the clip end
    t0 = np.arange(0, L - K)
    S = torch.from_numpy(full[e, t0]).to(device)
    truth = torch.from_numpy(np.stack([full[e, t0 + k] for k in range(1, K + 1)], 1)).to(device)
    A = torch.from_numpy(np.stack([acts[e, t0 + k] for k in range(K)], 1)).to(device)
    aux, rs = rep.extract_aux_state(S), rep.represent(S)
    ctx = ctx_all[e : e + 1].expand(len(t0), -1)
    out = []
    for k in range(K):
      aux, rs = dyn(rs, A[:, k], aux, ctx)
      ts = truth[:, k]
      t_aux, t_rep = rep.extract_aux_state(ts), rep.represent(ts)
      js, tjs = rep.joint_state(rs), rep.joint_state(t_rep)
      gz = lambda q: 2 * (q[..., 1:3] ** 2).sum(-1) - 1.0  # noqa: E731
      lv = rep.reconstruct_full_state(aux, rs)[..., 7 + N : 10 + N]
      out.append(torch.stack([
        (aux[:, 2] - t_aux[:, 2]).abs(),
        (aux[:, :3] - t_aux[:, :3]).norm(dim=-1),
        (gz(aux[:, 3:7]) - gz(t_aux[:, 3:7])).abs(),
        ((js[:, :N] - tjs[:, :N]) ** 2).mean(-1).sqrt(),
        ((js[:, N:] - tjs[:, N:]) ** 2).mean(-1).sqrt(),
        (lv - ts[:, 7 + N : 10 + N]).norm(dim=-1),
      ], -1))
    wm_err[e, t0] = torch.stack(out, 1).cpu().numpy().astype(np.float16)

for e in range(n_clips):
  fs_ = f"FAIL at {fail_step[e] * base.step_dt:.2f} s ({fail_term[e]})" if fail_step[e] >= 0 else "no failure"
  print(f"  {names[e]:50s} {fs_}", flush=True)
Tm = int(lengths.max())
np.savez_compressed(args.out, names=np.array(names), robot_qpos=robot_q[:, :Tm], ref_qpos=ref_q[:, :Tm],
                    lengths=lengths, fail_step=fail_step, fail_term=np.array(fail_term), vz=vz[:, :Tm],
                    z_err=robot_q[:, :Tm, 2] - ref_q[:, :Tm, 2],
                    actions=acts[:, :Tm].astype(np.float16), wm_err=wm_err[:, :Tm],
                    wm_err_names=np.array(["root_z", "root_pos", "tilt_gz", "joint_pos_rmse", "joint_vel_rmse",
                                           "root_linvel"]),
                    clip_frames=(ends - starts).cpu().numpy())
print(f"[diag] -> {args.out}")
env.close()
