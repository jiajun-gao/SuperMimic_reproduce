"""Paper App. E feasibility filter (arXiv 2610.28480 v2, p. 17) vs our "hover" rule, per clip (CPU, MuJoCo FK).

App. E (quoted rules, thresholds for the G1 retarget at 50 Hz), z_min(t) = min over body links of the link height:
  * Elevated support : z_min > 0.20 m for >= 0.6 s.
  * Ground penetration: z_min < -0.12 m (any frame), or < -0.08 m for > 80 % of the clip.
  * Floating feet    : for >= 0.5 s BOTH feet > 0.02 m above the floor (exact geom-to-plane distance of the foot
                       collision geometry) while the pelvis is upright, at standing height, and the body is nearly
                       stationary.  The paper does NOT give the upright / height / stationary thresholds; ours are
                       --upright-cos, --stand-z, --still-lin, --still-ang (printed into the output).
Our rule (2026-11-23 failure study): no collision geom within 3 cm of the floor for > 0.8 s ("hover").
Extra per-clip flags: initial-pose penetration (lowest collision geom in the first 0.1 s), support-prop names.

  python appE_check.py --names <csv with a 'name' column> --out appE.csv [--workers 4]
  python appE_check.py --all --out appE_all.csv --workers 16      # every packed clip (run as a job)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from multiprocessing import Pool

import mujoco
import numpy as np
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML

p = argparse.ArgumentParser()
p.add_argument("--packed", default="/work/hdd/bjdf/jgao15/supermimic_official/data/bones_seed_packed")
p.add_argument("--names", default="/work/hdd/bjdf/jgao15/supermimic_official/eval/boneseed_d3chonww/failure_features.csv")
p.add_argument("--all", action="store_true")
p.add_argument("--limit", type=int, default=0)
p.add_argument("--out", required=True)
p.add_argument("--workers", type=int, default=4)
p.add_argument("--fps", type=float, default=50.0)
p.add_argument("--upright-cos", type=float, default=0.9, help="pelvis z-axis . world z >= this (~26 deg)")
p.add_argument("--stand-z", type=float, default=0.65, help="pelvis height >= this [m] (G1 stands at ~0.79)")
p.add_argument("--still-lin", type=float, default=0.3, help="|root lin vel| <= this [m/s]")
p.add_argument("--still-ang", type=float, default=1.0, help="|root ang vel| <= this [rad/s]")
args = p.parse_args()

PROP_TERMS = ["crutch", "cane", "walker", "wheelchair", "stick", "swim", "bike", "horse", "rope", "pole"]

names_all = json.load(open(os.path.join(args.packed, "motion_names.json")))
ends = np.load(os.path.join(args.packed, "motion_ends.npy"))
starts = np.concatenate([[0], ends[:-1]])
if args.all:
  todo = list(range(len(names_all)))
else:
  want = [r["name"] for r in csv.DictReader(open(args.names))]
  idx = {n: i for i, n in enumerate(names_all)}
  todo = [idx[n] for n in want]
if args.limit:
  todo = todo[: args.limit]

_m = _d = _feet = _geoms = _rad = _half = _fl = _fr = None
_arr: dict = {}


def init() -> None:
  global _m, _d, _feet, _geoms
  _m = mujoco.MjModel.from_xml_path(str(G1_XML))
  _d = mujoco.MjData(_m)
  for k in ["root_pos_w", "root_quat_w", "joint_pos", "root_lin_vel_w", "root_ang_vel_w"]:
    _arr[k] = np.load(os.path.join(args.packed, f"{k}.npy"), mmap_mode="r")
  assert _m.nq == 7 + _arr["joint_pos"].shape[1]
  _geoms, _feet = [], {"left": [], "right": []}
  for g in range(_m.ngeom):
    n = mujoco.mj_id2name(_m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
    if not n.endswith("_collision"):
      continue
    _geoms.append(g)
    if re.search(r"foot\d_collision", n):
      side = "left" if n.startswith("left") else "right"
      _feet[side].append(g)
  assert _feet["left"] and _feet["right"], _feet
  global _rad, _half, _fl, _fr
  types = {int(_m.geom_type[g]) for g in _geoms}
  assert types <= {int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE)}, types
  _rad = np.array([_m.geom_size[g][0] for g in _geoms])
  _half = np.array([_m.geom_size[g][1] if int(_m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0
                    for g in _geoms])
  _fl = [_geoms.index(g) for g in _feet["left"]]
  _fr = [_geoms.index(g) for g in _feet["right"]]


def lowest_z(g: int) -> float:
  """Exact lowest point of a sphere / capsule / cylinder / box geom = signed distance to the plane z = 0."""
  # int(): `np.int32 in (enum, ...)` is False in MuJoCo 4.0.1 (== works) -> capsules silently fell back to rbound.
  t, s, pos, R = int(_m.geom_type[g]), _m.geom_size[g], _d.geom_xpos[g], _d.geom_xmat[g].reshape(3, 3)
  if t == mujoco.mjtGeom.mjGEOM_SPHERE:
    return pos[2] - s[0]
  if t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
    return pos[2] - abs(R[2, 2]) * s[1] - s[0]
  if t == mujoco.mjtGeom.mjGEOM_BOX:
    return pos[2] - float(np.abs(R[2, :]) @ s[:3])
  return pos[2] - _m.geom_rbound[g]


def longest_run(mask: np.ndarray) -> int:
  best = run = 0
  for x in mask:
    run = run + 1 if x else 0
    best = max(best, run)
  return best


def check(i: int) -> dict:
  a, b = int(starts[i]), int(ends[i])
  T = b - a
  rp, rq, jp = (np.asarray(_arr[k][a:b]) for k in ["root_pos_w", "root_quat_w", "joint_pos"])
  lv, av = np.asarray(_arr["root_lin_vel_w"][a:b]), np.asarray(_arr["root_ang_vel_w"][a:b])
  ng = len(_geoms)
  gz = np.zeros((T, ng))
  r22 = np.zeros((T, ng))
  zlink = np.zeros(T)
  for t in range(T):
    _d.qpos[:3], _d.qpos[3:7], _d.qpos[7:] = rp[t], rq[t], jp[t]
    mujoco.mj_kinematics(_m, _d)
    zlink[t] = _d.xpos[1:, 2].min()
    gz[t] = _d.geom_xpos[_geoms, 2]
    r22[t] = np.abs(_d.geom_xmat[_geoms, 8])
  # exact lowest point (= mj_geomDistance to the plane z=0) of spheres / capsules, vectorized over frames
  low = gz - _rad[None] - r22 * _half[None]
  zgeom = low.min(1)
  foot = np.stack([low[:, _fl].min(1), low[:, _fr].min(1)], 1)
  fps = args.fps
  up = 1 - 2 * (rq[:, 1] ** 2 + rq[:, 2] ** 2)  # wxyz -> pelvis z-axis . world z
  gate = ((up >= args.upright_cos) & (rp[:, 2] >= args.stand_z)
          & (np.linalg.norm(lv, axis=1) <= args.still_lin) & (np.linalg.norm(av, axis=1) <= args.still_ang))
  float_mask = (foot.min(1) > 0.02) & gate
  elev_run = longest_run(zlink > 0.20) / fps
  float_run = longest_run(float_mask) / fps
  hover_run = longest_run(zgeom > 0.03) / fps
  e_elev = elev_run >= 0.6
  e_pen = bool(zlink.min() < -0.12 or (zlink < -0.08).mean() > 0.8)
  e_float = float_run >= 0.5
  n0 = max(1, int(0.1 * fps))
  low = names_all[i].lower()
  return {
    "name": names_all[i], "frames": T,
    "appE": bool(e_elev or e_pen or e_float), "appE_elevated": bool(e_elev), "appE_penetration": e_pen,
    "appE_floating_feet": bool(e_float), "hover_0.8s": bool(hover_run > 0.8),
    "elev_run_s": round(elev_run, 2), "float_run_s": round(float_run, 2), "hover_run_s": round(hover_run, 2),
    "zlink_min_cm": round(100 * zlink.min(), 1), "frac_zlink_below_-8cm": round(float((zlink < -0.08).mean()), 3),
    "init_geom_min_cm": round(100 * zgeom[:n0].min(), 1),
    "init_penetration_3cm": bool(zgeom[:n0].min() < -0.03),
    "prop_name": "+".join(t for t in PROP_TERMS if t in low),
  }


if __name__ == "__main__":
  t0 = time.time()
  print(f"[appE] {len(todo)} clips, {args.workers} workers, gate: upright>={args.upright_cos} "
        f"pelvis_z>={args.stand_z} |v|<={args.still_lin} |w|<={args.still_ang}", flush=True)
  with Pool(args.workers, initializer=init) as pool:
    rows = pool.map(check, todo, chunksize=8)
  os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
  with open(args.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  print(f"[appE] wrote {args.out} in {time.time() - t0:.0f} s; App.E flagged {sum(r['appE'] for r in rows)}",
        flush=True)
