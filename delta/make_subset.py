"""Copy selected clips of a packed motion directory (mjlab pack_motions layout) into a new small packed dir.

  python delta/make_subset.py --input <packed dir> --names-file names.txt --output <new dir>
"""

import argparse
import json
import os
import shutil

import numpy as np

FIELDS = ("joint_pos", "joint_vel", "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w")

p = argparse.ArgumentParser()
p.add_argument("--input", default="/work/hdd/bjdf/jgao15/supermimic_official/data/bones_seed_packed")
p.add_argument("--names-file", required=True, help="one clip name per line (order is kept)")
p.add_argument("--output", required=True)
args = p.parse_args()

want = [x.strip() for x in open(args.names_file) if x.strip()]
names = json.load(open(os.path.join(args.input, "motion_names.json")))
idx = {n: i for i, n in enumerate(names)}
missing = [n for n in want if n not in idx]
if missing:
  raise SystemExit(f"{len(missing)} names not found, e.g. {missing[:3]}")
ends = np.load(os.path.join(args.input, "motion_ends.npy"))
starts = np.concatenate([[0], ends[:-1]])
sel = [idx[n] for n in want]
rows = np.concatenate([np.arange(starts[i], ends[i]) for i in sel])

tmp = args.output + ".tmp"
shutil.rmtree(tmp, ignore_errors=True)
os.makedirs(tmp)
np.save(os.path.join(tmp, "motion_ends.npy"), np.cumsum([ends[i] - starts[i] for i in sel]).astype(ends.dtype))
shutil.copy(os.path.join(args.input, "joint_names.json"), tmp)
json.dump(want, open(os.path.join(tmp, "motion_names.json"), "w"))
for f in FIELDS:
  arr = np.load(os.path.join(args.input, f"{f}.npy"), mmap_mode="r")
  np.save(os.path.join(tmp, f"{f}.npy"), np.ascontiguousarray(arr[rows]))
if os.path.exists(args.output):
  shutil.rmtree(args.output)
os.rename(tmp, args.output)
print(f"[subset] {len(sel)} clips, {len(rows)} frames -> {args.output}")
