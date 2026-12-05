"""Reference-motion features of BONES-SEED eval failures vs successes (CPU only, MuJoCo forward kinematics).

For every failed clip of the name-filtered set (filter_terms.json broad terms + jump_on) and a random sample of
passing clips, computes from the REFERENCE motion (not the policy):
  * which body parts touch the floor (lowest point < 3 cm) in the last 0.5 s before the failure step
  * max ground penetration, longest airborne interval, peak root angular speed, time spent inverted,
    fraction of frames with hand support
Writes a CSV per clip + prints a per-category summary.

  python delta/analyze_failures.py --results <eval dir>/results.json --packed <packed dir> --out <csv>
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re

import mujoco
import numpy as np
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML

p = argparse.ArgumentParser()
p.add_argument("--results", default="/work/hdd/bjdf/jgao15/supermimic_official/eval/boneseed_d3chonww/results.json")
p.add_argument("--packed", default="/work/hdd/bjdf/jgao15/supermimic_official/data/bones_seed_packed")
p.add_argument("--out", default="/work/hdd/bjdf/jgao15/supermimic_official/eval/boneseed_d3chonww/failure_features.csv")
p.add_argument("--n-pass", type=int, default=2000)
args = p.parse_args()

TERMS = json.load(open(os.path.join(os.path.dirname(args.results), "filter_terms.json")))["broad_terms"] + ["jump_on"]
CATS = [  # first match wins
  ("handstand", ["handstand"]),
  ("flip/roll/cartwheel", ["flip", "roll", "cartwheel", "somersault", "tumble"]),
  ("floor/kneel/get-up", ["crawl", "lying", "lie", "floor", "prone", "ground", "getup", "get_up", "push_up",
                          "pushup", "kneel", "inchworm"]),
  ("jump", ["jump", "hop", "leap"]),
  ("fall/stumble", ["fall", "stumble", "trip", "slip", "faint", "dying", "death", "dead", "hit", "shot", "knock"]),
  ("dance/kick/fight", ["dance", "kick", "punch", "fight", "martial", "spin", "choreograph"]),
  ("injured/crutch", ["injured", "crutch", "limp"]),
]


def category(name: str) -> str:
  low = name.lower()
  for k, ts in CATS:
    if any(t in low for t in ts):
      return k
  return "other"


res = json.load(open(args.results))["clips"]
packed_names = json.load(open(os.path.join(args.packed, "motion_names.json")))
assert [r["name"] for r in res] == packed_names
ends = np.load(os.path.join(args.packed, "motion_ends.npy"))
starts = np.concatenate([[0], ends[:-1]])
jp = np.load(os.path.join(args.packed, "joint_pos.npy"), mmap_mode="r")
rp = np.load(os.path.join(args.packed, "root_pos_w.npy"), mmap_mode="r")
rq = np.load(os.path.join(args.packed, "root_quat_w.npy"), mmap_mode="r")
rw = np.load(os.path.join(args.packed, "root_ang_vel_w.npy"), mmap_mode="r")

kept = [i for i, r in enumerate(res) if not any(t in r["name"].lower() for t in TERMS)]
fail = [i for i in kept if res[i]["failed"]]
random.seed(0)
passing = random.sample([i for i in kept if not res[i]["failed"]], args.n_pass)
print(f"kept {len(kept)} clips, {len(fail)} failed, sampling {len(passing)} passing", flush=True)

m = mujoco.MjModel.from_xml_path(str(G1_XML))
d = mujoco.MjData(m)
assert m.nq == 7 + jp.shape[1], (m.nq, jp.shape)
GROUPS = {"foot": r"foot\d_collision", "hand": r"(hand|wrist)_collision", "knee/shin": r"shin_collision",
          "pelvis/torso/head": r"(pelvis|torso|head)_collision", "thigh/hip": r"(thigh|hip)_collision",
          "arm": r"(elbow|shoulder)"}
gid = {k: [] for k in GROUPS}
for g in range(m.ngeom):
  n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
  if not n.endswith("_collision"):
    continue
  for k, pat in GROUPS.items():
    if re.search(pat, n):
      gid[k].append(g)
      break
all_g = [g for v in gid.values() for g in v]


def lowest_z(g: int) -> float:
  # int(): `np.int32 in (enum, ...)` is False in MuJoCo 4.0.1 -> capsules fell back to rbound (fixed 2026-11-26;
  # failure_features.csv of 11-23 was written with the bug: penetration overstated, contacts overstated).
  t, s, pos, R = int(m.geom_type[g]), m.geom_size[g], d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
  if t == mujoco.mjtGeom.mjGEOM_SPHERE:
    return pos[2] - s[0]
  if t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
    return pos[2] - abs(R[2, 2]) * s[1] - s[0]
  if t == mujoco.mjtGeom.mjGEOM_BOX:
    return pos[2] - float(np.abs(R[2, :]) @ s[:3])
  return pos[2] - m.geom_rbound[g]


CONTACT = 0.03
rows = []
for i in fail + passing:
  a, b = int(starts[i]), int(ends[i])
  T = b - a
  low = np.zeros((T, len(all_g)))
  for t in range(T):
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = rp[a + t], rq[a + t], jp[a + t]
    mujoco.mj_kinematics(m, d)
    low[t] = [lowest_z(g) for g in all_g]
  col = {k: [all_g.index(g) for g in v] for k, v in gid.items()}
  grp_low = {k: low[:, c].min(1) for k, c in col.items()}
  overall = low.min(1)
  q = np.asarray(rq[a:b])  # wxyz; pelvis up-axis z component = 1 - 2(x^2 + y^2)
  up_z = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)
  air = overall > CONTACT
  longest_air, run = 0, 0
  for x in air:
    run = run + 1 if x else 0
    longest_air = max(longest_air, run)
  r = res[i]
  ft = min(r["steps"], T - 1)
  w0 = max(0, ft - 25)
  support = [k for k in GROUPS if (grp_low[k][w0 : ft + 1] < CONTACT).any()]
  rows.append({
    "name": r["name"], "category": category(r["name"]), "failed": r["failed"], "dur_s": T / 50,
    "fail_s": r["steps"] / 50 if r["failed"] else "", "norm_return": round(r["norm_return"], 3),
    "support_before_fail": "+".join(k for k in support if k != "foot") if r["failed"] else "",
    "max_penetration_cm": round(-100 * min(overall.min(), 0.0), 1),
    "longest_air_s": longest_air / 50,
    "peak_root_angvel": round(float(np.linalg.norm(rw[a:b], axis=1).max()), 1),
    "inverted_frac": round(float((up_z < 0).mean()), 3),
    "hand_support_frac": round(float((grp_low["hand"] < CONTACT).mean()), 3),
    "nonfoot_support_frac": round(float((np.minimum.reduce([grp_low[k] for k in GROUPS if k != "foot"])
                                          < CONTACT).mean()), 3),
  })

with open(args.out, "w", newline="") as fh:
  w = csv.DictWriter(fh, fieldnames=list(rows[0]))
  w.writeheader()
  w.writerows(rows)
print("wrote", args.out)


def summ(sel: list[dict], label: str) -> None:
  if not sel:
    return
  f = lambda k: np.array([float(x[k]) for x in sel])  # noqa: E731
  print(f"{label:24s} n={len(sel):5d}  pen>3cm {np.mean(f('max_penetration_cm') > 3):5.1%}  "
        f"air>0.4s {np.mean(f('longest_air_s') > 0.4):5.1%}  angvel>8 {np.mean(f('peak_root_angvel') > 8):5.1%}  "
        f"inverted>5% {np.mean(f('inverted_frac') > 0.05):5.1%}  hands>10% {np.mean(f('hand_support_frac') > 0.1):5.1%}  "
        f"nonfoot>20% {np.mean(f('nonfoot_support_frac') > 0.2):5.1%}")


F = [x for x in rows if x["failed"]]
P = [x for x in rows if not x["failed"]]
print("\n== reference features (fraction of clips)")
summ(P, "PASSING sample")
summ(F, "FAILED all")
for k in [c for c, _ in CATS] + ["other"]:
  summ([x for x in F if x["category"] == k], "  failed " + k)
from collections import Counter  # noqa: E402

print("\n== non-foot body parts touching the floor in the reference, 0.5 s before the failure")
print(Counter(x["support_before_fail"] or "feet only" for x in F).most_common(12))
