"""Convert the LAFAN1 G1 CSVs on disk to the official SuperMimic motion .npz format.

Uses the official converter's MotionLoader (mjlab/scripts/csv_to_npz.py: CSV
[pos(3), quat_xyzw(4), 29 joints] at 30 fps -> 50 fps, finite-difference
velocities, `arrays()` field layout) but writes one local .npz per clip instead of
/tmp/motion.npz + a W&B registry upload. Idempotent: existing outputs are skipped.

  python delta/convert_lafan1.py                       # all 40 clips
  python delta/convert_lafan1.py --only dance1_subject1 --output /some/dir
"""

import argparse
import glob
import os

import numpy as np

from mjlab.scripts.csv_to_npz import MotionLoader

p = argparse.ArgumentParser()
p.add_argument("--input", default="/work/hdd/bjdf/jgao15/supermimic/data/raw/lafan1/g1")
p.add_argument(
  "--output", default="/work/hdd/bjdf/jgao15/supermimic_official/data/lafan1_npz"
)
p.add_argument("--input-fps", type=float, default=30.0)
p.add_argument("--output-fps", type=float, default=50.0)
p.add_argument("--only", default=None, help="only CSVs whose name contains this")
args = p.parse_args()

files = sorted(glob.glob(os.path.join(args.input, "*.csv")))
if args.only:
  files = [f for f in files if args.only in os.path.basename(f)]
if not files:
  raise SystemExit(f"no CSVs found in {args.input} (only={args.only})")
os.makedirs(args.output, exist_ok=True)

total_frames = 0
for f in files:
  out = os.path.join(args.output, os.path.splitext(os.path.basename(f))[0] + ".npz")
  if os.path.exists(out):
    total_frames += np.load(out)["joint_pos"].shape[0]
    continue
  m = MotionLoader(
    motion_file=f, input_fps=args.input_fps, output_fps=args.output_fps, device="cpu"
  )
  arr = m.arrays()
  # Sanity checks: unit wxyz quaternions, finite values, plausible pelvis height.
  qn = np.linalg.norm(arr["root_quat_w"], axis=1)
  assert np.allclose(qn, 1.0, atol=1e-3), f"{f}: non-unit root quaternions"
  assert all(np.isfinite(v).all() for k, v in arr.items() if k != "joint_names")
  z = arr["root_pos_w"][:, 2]
  print(f"  root z range {z.min():.2f}..{z.max():.2f} m")
  np.savez(out + ".tmp.npz", **arr)
  os.replace(out + ".tmp.npz", out)
  total_frames += arr["joint_pos"].shape[0]

print(f"[DONE] {len(files)} clips, {total_frames} frames "
      f"({total_frames / args.output_fps / 60:.1f} min) in {args.output}")
