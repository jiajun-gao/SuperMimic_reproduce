"""Pack the existing (unofficial-format) BONES-SEED npz clips into the official packed layout.

Input: per-clip npz from the old reproduction (`body_pos_w/body_quat_w/body_lin_vel_w/
body_ang_vel_w` of 30 bodies, body 0 = pelvis, wxyz quats, 50 fps, plus joint_pos/vel).
Output: the directory layout of `mjlab.scripts.pack_motions` / read by `MotionLoader`:
  joint_pos.npy joint_vel.npy root_pos_w.npy root_quat_w.npy root_lin_vel_w.npy
  root_ang_vel_w.npy motion_ends.npy joint_names.json motion_names.json
root_* = body_*[:, 0] (verified against the official csv_to_npz on LAFAN1 dance1_subject1).
Only the 6 needed fields are kept per clip (the full old clips would need ~90 GB of RAM).
Writes into <output>.tmp and renames to <output> only after all checks pass.

  python delta/pack_boneseed.py                         # full set
  python delta/pack_boneseed.py --limit 200 --output /some/test_dir
"""

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from mjlab.scripts.csv_to_npz import JOINT_NAMES  # official joint order

FIELDS = (
  "joint_pos",
  "joint_vel",
  "root_pos_w",
  "root_quat_w",
  "root_lin_vel_w",
  "root_ang_vel_w",
)

p = argparse.ArgumentParser()
p.add_argument("--input", default="/work/hdd/bjdf/jgao15/supermimic/data/npz/bones_seed")
p.add_argument(
  "--output",
  default="/work/hdd/bjdf/jgao15/supermimic_official/data/bones_seed_packed",
)
p.add_argument("--workers", type=int, default=32)
p.add_argument("--limit", type=int, default=0, help="only the first N clips (testing)")
args = p.parse_args()

names = sorted(n for n in os.listdir(args.input) if n.endswith(".npz"))
if args.limit:
  names = names[: args.limit]
if not names:
  raise SystemExit(f"no npz in {args.input}")
if os.path.exists(args.output):
  raise SystemExit(f"{args.output} exists; remove it first")
tmp = args.output + ".tmp"
shutil.rmtree(tmp, ignore_errors=True)
os.makedirs(tmp)
print(f"[pack] {len(names)} clips from {args.input} ({args.workers} threads)", flush=True)
expected_joints = list(JOINT_NAMES)


def read(name: str) -> dict[str, np.ndarray]:
  d = np.load(os.path.join(args.input, name))
  fps = float(np.asarray(d["fps"]).reshape(-1)[0])
  if fps != 50.0:
    raise ValueError(f"{name}: fps {fps}")
  if [str(s) for s in d["body_names"]][0] != "pelvis":
    raise ValueError(f"{name}: body 0 is not pelvis")
  if [str(s) for s in d["joint_names"]] != expected_joints:
    raise ValueError(f"{name}: joint order differs from the official one")
  out = {
    "joint_pos": d["joint_pos"],
    "joint_vel": d["joint_vel"],
    "root_pos_w": d["body_pos_w"][:, 0],
    "root_quat_w": d["body_quat_w"][:, 0],
    "root_lin_vel_w": d["body_lin_vel_w"][:, 0],
    "root_ang_vel_w": d["body_ang_vel_w"][:, 0],
  }
  out = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in out.items()}
  n = out["joint_pos"].shape[0]
  for k, v in out.items():
    if v.shape[0] != n or not np.isfinite(v).all():
      raise ValueError(f"{name}: bad {k} {v.shape}")
  if not np.allclose(np.linalg.norm(out["root_quat_w"], axis=1), 1.0, atol=1e-3):
    raise ValueError(f"{name}: non-unit root quaternion")
  return out


t0 = time.time()
clips: list[dict[str, np.ndarray]] = []
with ThreadPoolExecutor(max_workers=args.workers) as pool:
  for i, clip in enumerate(pool.map(read, names), 1):
    clips.append(clip)
    if i % 10000 == 0:
      print(f"[pack]   read {i}/{len(names)} ({time.time() - t0:.0f} s)", flush=True)
print(f"[pack] read done in {time.time() - t0:.0f} s", flush=True)

lengths = np.array([c["joint_pos"].shape[0] for c in clips], dtype=np.int64)
np.save(os.path.join(tmp, "motion_ends.npy"), np.cumsum(lengths))
with open(os.path.join(tmp, "joint_names.json"), "w") as fh:
  json.dump(expected_joints, fh)
with open(os.path.join(tmp, "motion_names.json"), "w") as fh:
  json.dump([os.path.splitext(n)[0] for n in names], fh)
for field in FIELDS:
  merged = np.concatenate([c.pop(field) for c in clips], axis=0)
  np.save(os.path.join(tmp, f"{field}.npy"), merged)
  print(f"[pack]   {field}: {merged.shape} ({merged.nbytes / 1e9:.2f} GB)", flush=True)
  del merged
del clips

# Verify: re-read the packed arrays and compare random clips with their sources.
ends = np.load(os.path.join(tmp, "motion_ends.npy"))
starts = np.concatenate([[0], ends[:-1]])
packed = {f: np.load(os.path.join(tmp, f"{f}.npy"), mmap_mode="r") for f in FIELDS}
assert all(packed[f].shape[0] == ends[-1] for f in FIELDS)
rng = np.random.default_rng(0)
for i in rng.choice(len(names), size=min(50, len(names)), replace=False):
  src = read(names[i])
  for f in FIELDS:
    assert np.array_equal(packed[f][starts[i] : ends[i]], src[f]), (names[i], f)
os.rename(tmp, args.output)
print(
  f"[pack] DONE {len(names)} clips, {int(ends[-1])} frames "
  f"({ends[-1] / 50 / 3600:.1f} h) -> {args.output} in {time.time() - t0:.0f} s",
  flush=True,
)
