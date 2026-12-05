"""Pre-deployment check of a proprio SuperMimic policy on a few chosen clips.

Two modes (one process per call; run_deploy_check.sh runs them all):

  --mode stress --condition <name>
      PyTorch actor, `--reps` rollouts per clip in parallel, each clip once from frame 0.
      Conditions (training DR = foot friction U(0.3, 1.2), torso CoM offset, encoder bias +-0.01;
      noise = the training proprio noise spec; pushes were NOT in training):
        nominal            benchmark setting (no DR, no noise)
        dr_noise           training DR + proprio noise
        dr_noise_delay1    + 1 control step (20 ms) action latency
        dr_noise_delay2    + 2 steps (40 ms)
        dr_noise_push_light  + root velocity kicks xy +-0.3 m/s, roll/pitch +-0.2, yaw +-0.3 rad/s every 2-4 s
        dr_noise_push_mjlab  + mjlab tracking default kicks (xy +-0.5 m/s, z +-0.2, rp +-0.52, yaw +-0.78) every 1-3 s
      Per rollout: fall (training termination before clip end), normalized return (paper def),
      root xy drift vs reference, peak |actuator force| / force limit, peak |joint vel|.

  --mode onnx
      Exports one ONNX per clip (mjlab tracking deploy contract, motion baked in) + ref npz +
      deploy_contract.json, then drives the simulator from onnxruntime (CPU) using a numpy
      observation builder (`DeployPolicy`) fed only robot-measurable signals: IMU quaternion (with a
      heading offset, removed by start-up yaw alignment), gyro, joint pos/vel, last action,
      time step. Every step it compares the numpy obs and the ONNX action with the PyTorch path.

  python deploy_check.py --mode stress --condition dr_noise --run-config checkpoints/lr25gj5b_it319k/run_config.json \
      --ckpt-dir <dir with actor.pt + world_model.pt> --motion-dir <packed dir> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque

import mjlab.tasks  # noqa: F401
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.events import push_by_setting_velocity
from mjlab.managers.event_manager import EventTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.representations import (
  GOAL_FRAME_STRIDE,
  NUM_GOAL_FRAMES,
  extract_actor_goal,
)
from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td

CONDITIONS = {
  "nominal": dict(dr=False, noise=False, delay=0, push=None),
  "dr_noise": dict(dr=True, noise=True, delay=0, push=None),
  "dr_noise_delay1": dict(dr=True, noise=True, delay=1, push=None),
  "dr_noise_delay2": dict(dr=True, noise=True, delay=2, push=None),
  "dr_noise_push_light": dict(dr=True, noise=True, delay=0, push=(
    (2.0, 4.0), {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "roll": (-0.2, 0.2), "pitch": (-0.2, 0.2),
                 "yaw": (-0.3, 0.3)})),
  "dr_noise_push_mjlab": dict(dr=True, noise=True, delay=0, push=(
    (1.0, 3.0), {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.2, 0.2), "roll": (-0.52, 0.52),
                 "pitch": (-0.52, 0.52), "yaw": (-0.78, 0.78)})),
}

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["stress", "onnx"], required=True)
p.add_argument("--condition", default="nominal", choices=list(CONDITIONS))
p.add_argument("--task", default="SuperMimic-GenCoord-G1")
src_cfg = p.add_mutually_exclusive_group(required=True)
src_cfg.add_argument("--wandb-path", help="entity/project/run_id: runner cfg from W&B")
src_cfg.add_argument("--run-config", help="exported run config JSON (checkpoints/<run>/run_config.json), no W&B")
p.add_argument("--ckpt-dir", required=True)
p.add_argument("--motion-dir", required=True, help="small packed dir (make_subset.py)")
p.add_argument("--out-dir", required=True)
p.add_argument("--reps", type=int, default=128)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--save-rollouts", default=None, help="npz of robot/ref qpos for delta/render_rollout.py")
p.add_argument("--ort-path", default=os.path.expanduser("~/smo_eval/pylib"))
args = p.parse_args()

configure_torch_backends()
torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = "cuda:0"
t0 = time.time()
os.makedirs(args.out_dir, exist_ok=True)
cond = CONDITIONS[args.condition] if args.mode == "stress" else CONDITIONS["nominal"]

if args.run_config:
  exported = json.load(open(os.path.expanduser(args.run_config)))
  runner_cfg = load_runner_cfg(exported)
  run_name = exported.get("run_name", "")
else:
  import wandb  # noqa: E402

  run = wandb.Api().run(args.wandb_path)
  runner_cfg = load_runner_cfg(run.config)
  run_name = run.name
check_representation_matches(args.task, runner_cfg.representation)

names = json.load(open(os.path.join(args.motion_dir, "motion_names.json")))
n_clips = len(names)
reps = args.reps if args.mode == "stress" else 1
num_envs = n_clips * reps

# ---- env -------------------------------------------------------------------------------
env_cfg = load_env_cfg(args.task, play=True)
env_cfg.observations["actor"].enable_corruption = False  # noise added below, training spec
ev = env_cfg.events
if not cond["dr"]:
  ev["foot_friction"].params["ranges"] = (1.0, 1.0)
  ev["base_com"].params["ranges"] = {k: (0.0, 0.0) for k in ev["base_com"].params["ranges"]}
  ev["encoder_bias"].params["bias_range"] = (0.0, 0.0)
if cond["push"] is not None:
  ev["push_robot"] = EventTermCfg(func=push_by_setting_velocity, mode="interval",
                                  interval_range_s=cond["push"][0],
                                  params={"velocity_range": cond["push"][1]})
cmd_cfg = env_cfg.commands["motion"]
cmd_cfg.motion_file = args.motion_dir
cmd_cfg.sampling_mode = "start"
cmd_cfg.joint_position_range = (0.0, 0.0)
env_cfg.scene.num_envs = num_envs

env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
base = env.unwrapped
cmd = base.command_manager.get_term("motion")
motion = cmd.motion
robot = cmd.robot
ends = motion.motion_ends
starts = torch.cat([torch.zeros(1, dtype=torch.long, device=device), ends[:-1]])
assert list(motion.motion_names) == names

wm = build_world_model(runner_cfg, env, device)
wm.load_bundle(torch.load(os.path.join(args.ckpt_dir, "world_model.pt"), map_location=device))
wm.dynamics.eval()
rep = wm.representation
actor = build_actor(runner_cfg, wm, device)
actor.load_state_dict(torch.load(os.path.join(args.ckpt_dir, "actor.pt"), map_location=device))
actor.eval()
actor.set_slot_mix({"motion": 1.0})
assert rep.actor_obs_mode == "proprio", "only proprio policies are deployable"
H = actor.history_length
A = base.action_manager.total_action_dim
widths = rep.proprio_term_widths(A)
dt = base.step_dt
rm = base.reward_manager
term_names = list(rm.active_terms)
weights = torch.tensor([rm.get_term_cfg(n).weight for n in term_names], device=device)
pos_mask = weights > 0
max_r = float(weights[pos_mask].sum()) * dt
tm = base.termination_manager

ctrl_ids = robot.indexing.ctrl_ids
mjm = base.sim.mj_model
ctrl_np = ctrl_ids.cpu().numpy() if isinstance(ctrl_ids, torch.Tensor) else np.arange(mjm.nu)[ctrl_ids]
_lim = np.abs(mjm.actuator_forcerange[ctrl_np, 1]).astype(np.float32)
_lim[_lim == 0] = np.inf  # unlimited actuator -> ratio 0
force_lim = torch.tensor(_lim, device=device)
act_names = [mjm.actuator(int(i)).name for i in ctrl_np]
print(f"[deploy] mode {args.mode} cond {args.condition} | {n_clips} clips x {reps} = {num_envs} envs | "
      f"H {H} widths {widths} dt {dt} | force limits {force_lim.min():.0f}-{force_lim.max():.0f} Nm", flush=True)

clip_of_env = torch.arange(num_envs, device=device) % n_clips


def place_all() -> None:
  for e in range(num_envs):
    cmd.reset_to_frame(torch.tensor([e], device=device), int(starts[clip_of_env[e]]))
  base.scene.write_data_to_sim()
  base.sim.forward()
  base.sim.sense()
  cmd.update_relative_body_poses()
  base.observation_manager.compute(update_history=True)


def to_term_major(hist: torch.Tensor) -> torch.Tensor:
  """(B, H, D) frame-major -> (B, H*D) mjlab term-major ([term0_t0..tH-1, term1_t0..tH-1, ...])."""
  parts, off = [], 0
  for w in widths:
    parts.append(hist[:, :, off:off + w].reshape(hist.shape[0], -1))
    off += w
  return torch.cat(parts, dim=-1)


# ======================================================================================
# numpy deploy-side observation builder (what a robot controller has to implement)
# ======================================================================================
def q_mul(a, b):
  w1, x1, y1, z1 = a
  w2, x2, y2, z2 = b
  return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                   w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def q_conj(q):
  return np.array([q[0], -q[1], -q[2], -q[3]])


def q_to_mat(q):
  w, x, y, z = q / np.linalg.norm(q)
  return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                   [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                   [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def q_yaw(q):
  w, x, y, z = q
  return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def q_from_yaw(yaw):
  return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


class DeployPolicy:
  """ONNX + numpy obs for one clip. Inputs per 50 Hz step: IMU quat (wxyz, any heading), gyro (body),
  joint pos / vel (policy joint order), time step since clip start. Output: raw action; motor target =
  default_joint_pos + action_scale * action, tracked by PD (kp/kd from metadata)."""

  def __init__(self, onnx_path: str, ref_path: str, ort):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4  # explicit count: no thread-affinity pinning inside Slurm cgroups
    so.inter_op_num_threads = 1
    self.sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    meta = self.sess.get_modelmeta().custom_metadata_map
    self.meta = meta
    self.default = np.array([float(v) for v in meta["default_joint_pos"].split(",")], np.float32)
    ref = np.load(ref_path)
    self.jp, self.jv, self.rq = ref["joint_pos"], ref["joint_vel"], ref["root_quat_w"]
    self.T = len(self.jp)
    self.H = int(float(meta["history_length"]))
    self.widths = [int(float(v)) for v in meta["term_widths"].split(",")]
    self.n_goal, self.stride = int(float(meta["goal_window_frames"])), int(float(meta["goal_window_stride"]))

  def reset(self, imu_quat, gyro, qj, dq):
    # Heading alignment: rotate the IMU frame so the robot's start heading equals the clip's.
    self.yaw_fix = q_from_yaw(q_yaw(self.rq[0]) - q_yaw(imu_quat))
    self.last_action = np.zeros(self.widths[-1], np.float32)
    frame = self._frame(imu_quat, gyro, qj, dq)
    self.ring = [np.repeat(f[None], self.H, 0) for f in frame]

  def _frame(self, imu_quat, gyro, qj, dq):
    q = q_mul(self.yaw_fix, imu_quat)
    grav = q_to_mat(q).T @ np.array([0.0, 0.0, -1.0])
    return [grav.astype(np.float32), np.asarray(gyro, np.float32), (qj - self.default).astype(np.float32),
            np.asarray(dq, np.float32), self.last_action.copy()]

  def goal(self, t, imu_quat):
    idx = np.minimum(t + np.arange(self.n_goal) * self.stride, self.T - 1)
    content = np.concatenate([self.jp[idx], self.jv[idx]], axis=-1).reshape(-1)
    q_inv = q_conj(q_mul(self.yaw_fix, imu_quat))
    rot6d = [q_to_mat(q_mul(q_inv, self.rq[i]))[:, :2].reshape(-1) for i in idx]
    return np.concatenate([content, np.concatenate(rot6d)]).astype(np.float32)

  def step(self, t, imu_quat, gyro, qj, dq, first=False):
    if not first:
      frame = self._frame(imu_quat, gyro, qj, dq)
      self.ring = [np.concatenate([r[1:], f[None]], 0) for r, f in zip(self.ring, frame, strict=True)]
    hist = np.concatenate([r.reshape(-1) for r in self.ring])
    x = np.concatenate([hist, self.goal(t, imu_quat)])[None].astype(np.float32)
    out = self.sess.run(None, {"obs": x, "time_step": np.array([[t]], np.float32)})
    self.last_action = out[0][0].astype(np.float32)
    return self.last_action, x[0]


# ======================================================================================
def export_onnx() -> list[dict]:
  from mjlab.rl.exporter_utils import attach_metadata_to_onnx

  from supermimic.runners.exporter import (
    _export_motion_graph,
    _MotionDeployWrapper,
    _tracking_metadata,
  )

  out = []
  for c, name in enumerate(names):
    s, e = int(starts[c]), int(ends[c])
    d = os.path.join(args.out_dir, "onnx", name)
    os.makedirs(d, exist_ok=True)
    w = _MotionDeployWrapper(actor, base, "motion", widths)
    for b in ["_joint_pos", "_joint_vel", "_body_pos_w", "_body_quat_w", "_body_lin_vel_w", "_body_ang_vel_w"]:
      setattr(w, b, getattr(w, b)[s:e].clone())
    w._time_step_total = e - s
    path = _export_motion_graph(w, d, "policy.onnx")
    meta = _tracking_metadata(base, run_name)
    actor_terms = list(meta["observation_names"])
    goal_terms = [n for n in base.observation_manager.active_terms["goal"] if n != "motion_anchor_pos_b"]
    meta["observation_names"] = actor_terms + goal_terms
    meta["observation_history_lengths"] = [H] * len(actor_terms) + [1] * len(goal_terms)
    meta.update(history_length=H, term_widths=widths, goal_window_frames=NUM_GOAL_FRAMES,
                goal_window_stride=GOAL_FRAME_STRIDE, control_dt=dt, clip_name=name, clip_frames=e - s,
                checkpoint=args.ckpt_dir)
    attach_metadata_to_onnx(path, meta)
    ref = {k: getattr(motion, k)[s:e].cpu().numpy() for k in
           ["joint_pos", "joint_vel", "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w"]}
    np.savez(os.path.join(d, "reference.npz"), **ref)
    goal_dim = NUM_GOAL_FRAMES * (2 * A + 6)
    contract = {
      "clip": name, "frames": e - s, "control_dt": dt, "joint_names": meta["joint_names"],
      "default_joint_pos": meta["default_joint_pos"], "action_scale": meta["action_scale"],
      "joint_stiffness_kp": meta["joint_stiffness"], "joint_damping_kd": meta["joint_damping"],
      "motor_target": "default_joint_pos + action_scale * action (PD on the motor side)",
      "onnx_inputs": {"obs": f"(1, {H * sum(widths)} + {goal_dim}) float32",
                      "time_step": "(1, 1) float32, control steps since clip start"},
      "obs_history_part": f"term-major, H={H} oldest..newest per term; terms (widths {widths}) = "
                          "projected_gravity, base_ang_vel (IMU gyro, body frame), joint_pos - default, "
                          "joint_vel, last raw action; at start every slot holds the first frame "
                          "(last action = 0)",
      "obs_goal_part": f"{NUM_GOAL_FRAMES} reference frames t + k*{GOAL_FRAME_STRIDE} (clamped to the last "
                       f"frame): [joint_pos({A}), joint_vel({A})] per frame, then per frame rot6d of "
                       "inv(q_robot) * q_ref_root (first two columns of R, row-major)",
      "heading": "q_robot = yaw_fix * q_imu, yaw_fix = Rz(yaw(q_ref_root[0]) - yaw(q_imu at start))",
      "reference_file": "reference.npz (joint_pos, joint_vel, root_quat_w wxyz, ...)",
      "no_position_input": "global position is not observed; the robot drifts freely in xy",
    }
    json.dump(contract, open(os.path.join(d, "deploy_contract.json"), "w"), indent=1)
    out.append({"name": name, "onnx": path, "ref": os.path.join(d, "reference.npz")})
    print(f"[deploy] exported {path} ({os.path.getsize(path) / 1e6:.1f} MB)", flush=True)
  return out


# ======================================================================================
env.reset()
place_all()
sim_ctx = wm.sim_context.read(base)

ort_pols = None
if args.mode == "onnx":
  sys.path.insert(0, args.ort_path)
  import onnxruntime as ort

  exported = export_onnx()
  ort_pols = [DeployPolicy(x["onnx"], x["ref"], ort) for x in exported]
  yaw_off = np.resize(np.array([0.0, 1.3, -2.1, 0.7, -0.4]), n_clips)  # fake IMU heading offsets, cycled over clips
  max_obs_diff = np.zeros(n_clips)
  max_act_diff = np.zeros(n_clips)

active = torch.ones(num_envs, dtype=torch.bool, device=device)
ret = torch.zeros(num_envs, device=device)
steps = torch.zeros(num_envs, dtype=torch.long, device=device)
peak_force = torch.zeros(num_envs, A, device=device)
sat_steps = torch.zeros(num_envs, device=device)
peak_qd = torch.zeros(num_envs, device=device)
drift_max = torch.zeros(num_envs, device=device)
drift_last = torch.zeros(num_envs, device=device)
failed = torch.zeros(num_envs, dtype=torch.bool, device=device)
history = None
prev_out = torch.zeros(num_envs, A, device=device)
queue: deque = deque()
it = 0
save = args.save_rollouts is not None
if save:
  max_len = int((ends - starts).max())
  robot_q = np.zeros((num_envs, max_len, 7 + A), np.float32)
  ref_q = np.zeros((num_envs, max_len, 7 + A), np.float32)

with torch.no_grad():
  while active.any():
    obs = env.get_observations()
    sensor = rep.compute_actor_sensor(rep.represent(obs["full_state"]), sim_ctx, sim_actor_obs=obs["actor"])
    sensor = sensor.clone()
    sensor[:, -A:] = prev_out  # last action = the policy's own last output (deploy-faithful)
    if cond["noise"]:
      sensor = rep.add_proprio_noise(sensor)
    history = sensor.unsqueeze(1).repeat(1, H, 1) if history is None else torch.cat(
      [history[:, 1:], sensor.unsqueeze(1)], dim=1)
    goal = extract_actor_goal(obs["goal"])
    act = actor(build_actor_obs_td({"motion": goal}, history))

    if ort_pols is not None:
      torch_x = torch.cat([to_term_major(history), goal], dim=-1).cpu().numpy()
      quat = robot.data.root_link_quat_w.cpu().numpy()
      gyro = obs["actor"][:, 3:6].cpu().numpy()
      qj = robot.data.joint_pos.cpu().numpy()
      dq = robot.data.joint_vel.cpu().numpy()
      t_rel = (cmd.time_steps - starts[clip_of_env]).cpu().numpy()
      ort_act = act.clone()
      for e in range(num_envs):
        if not active[e]:
          continue
        imu_q = q_mul(q_from_yaw(yaw_off[e]), quat[e])
        pol = ort_pols[e]
        if it == 0:
          pol.reset(imu_q, gyro[e], qj[e], dq[e])
        a, x = pol.step(int(t_rel[e]), imu_q, gyro[e], qj[e], dq[e], first=(it == 0))
        max_obs_diff[e] = max(max_obs_diff[e], float(np.abs(x - torch_x[e]).max()))
        max_act_diff[e] = max(max_act_diff[e], float(np.abs(a - act[e].cpu().numpy()).max()))
        ort_act[e] = torch.from_numpy(a).to(device)
      act = ort_act  # the simulator is driven by the ONNX policy

    if save:
      tt = cmd.time_steps
      rq = torch.cat([robot.data.root_link_pos_w - base.scene.env_origins, robot.data.root_link_quat_w,
                      robot.data.joint_pos], dim=-1).cpu().numpy()
      fq = torch.cat([motion.root_pos_w[tt], motion.root_quat_w[tt], motion.joint_pos[tt]], dim=-1).cpu().numpy()
      st_np = steps.cpu().numpy()
      for e in torch.nonzero(active).squeeze(-1).tolist():
        if st_np[e] < max_len:
          robot_q[e, st_np[e]] = rq[e]
          ref_q[e, st_np[e]] = fq[e]

    prev_out = act.clone()
    if cond["delay"] > 0:
      if not queue:
        queue.extend([act.clone()] * cond["delay"])
      queue.append(act.clone())
      send = queue.popleft()
    else:
      send = act

    _, rew, dones, _ = env.step(send)
    it += 1
    ret += rew * active
    steps += active.long()
    f = robot.data.actuator_force.abs()
    peak_force = torch.maximum(peak_force, f * active[:, None])
    sat_steps += ((f / force_lim > 0.95).any(-1) & active).float()
    peak_qd = torch.maximum(peak_qd, robot.data.joint_vel.abs().max(-1).values * active)
    ref_xy = motion.root_pos_w[cmd.time_steps][:, :2] + base.scene.env_origins[:, :2]
    d = (robot.data.root_link_pos_w[:, :2] - ref_xy).norm(dim=-1)
    drift_max = torch.maximum(drift_max, d * active)
    drift_last = torch.where(active, d, drift_last)

    done = dones.bool() & active
    if done.any():
      failed |= done & tm.terminated
      active &= ~done
    if it % 500 == 0:
      print(f"[deploy]   step {it}, active {int(active.sum())}, falls {int(failed.sum())} "
            f"({time.time() - t0:.0f} s)", flush=True)

# ---- results ------------------------------------------------------------------------------
full = (ends - starts - 1).clamp(min=1)[clip_of_env]
nret = (ret / (max_r * full)).cpu().numpy()
ratio = (peak_force / force_lim).cpu().numpy()
res = {"mode": args.mode, "condition": args.condition if args.mode == "stress" else "onnx_closed_loop",
       "condition_cfg": cond, "reps": reps, "checkpoint": args.ckpt_dir, "seconds": time.time() - t0,
       "clips": {}}
for c, name in enumerate(names):
  m = (clip_of_env == c).cpu().numpy()
  fr = failed.cpu().numpy()[m]
  st = steps.cpu().numpy()[m]
  worst = ratio[m].max(0)
  top = np.argsort(-worst)[:3]
  r = {
    "frames": int(ends[c] - starts[c]), "rollouts": int(m.sum()), "falls": int(fr.sum()),
    "fall_rate": float(fr.mean()), "fall_steps": sorted(st[fr].tolist())[:20],
    "norm_return_mean": float(nret[m].mean()), "norm_return_min": float(nret[m].min()),
    "drift_max_m_mean": float(drift_max.cpu().numpy()[m].mean()),
    "drift_max_m_max": float(drift_max.cpu().numpy()[m].max()),
    "drift_end_m_mean": float(drift_last.cpu().numpy()[m].mean()),
    "peak_force_ratio_max": float(worst.max()),
    "peak_force_top3": {act_names[i]: round(float(worst[i]), 3) for i in top},
    "steps_any_force_gt95pct_mean": float(sat_steps.cpu().numpy()[m].mean()),
    "peak_joint_vel_max": float(peak_qd.cpu().numpy()[m].max()),
  }
  if ort_pols is not None:
    r.update(onnx_max_obs_diff=float(max_obs_diff[c]), onnx_max_action_diff=float(max_act_diff[c]),
             imu_yaw_offset=float(yaw_off[c]))
  res["clips"][name] = r
if save:
  # one rollout per env; names repeat when reps > 1 (rep k of clip c is env k * n_clips + c)
  np.savez_compressed(args.save_rollouts, names=np.array([names[int(c)] for c in clip_of_env.tolist()]),
                      robot_qpos=robot_q, ref_qpos=ref_q, lengths=steps.cpu().numpy(), norm_return=nret,
                      failed=failed.cpu().numpy())
  print(f"[deploy] rollouts -> {args.save_rollouts}", flush=True)
tag = "onnx_closed_loop" if args.mode == "onnx" else args.condition
path = os.path.join(args.out_dir, f"{tag}.json")
json.dump(res, open(path, "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)
print(f"[deploy] DONE -> {path}", flush=True)
env.close()
