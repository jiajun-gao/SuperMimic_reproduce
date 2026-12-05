"""Write a filtered copy of a packed motion directory (mjlab pack_motions layout), dropping clips whose
name contains any filter term — our approximation of the paper's Appendix E filtering of BONES-SEED.

Paper App. E: name filter ("stair, ladder, box, chair, sit, climb, jump off 50cm, look over fence", adapted
from SONIC's list plus a few terms; 142,220 -> 129,667) and a physics feasibility filter (-> 129,514; elevated
support, ground penetration, floating feet). The full list is unpublished, so we use the named terms plus obvious
terrain/object terms, and `jump_on` for the elevated-support clips the feasibility pass would catch.

  python delta/filter_packed.py --input <packed dir> --output <new packed dir>
"""

import argparse
import json
import os
import shutil
import time

import numpy as np

TERMS = [
  # named in the paper
  "stair", "ladder", "box", "chair", "sit", "climb", "jump_off", "fence",
  # obvious terrain / object terms (ours)
  "table", "bench", "wall", "obstacle", "ledge", "rail", "car_", "bar_", "rope", "vault", "seat", "object",
  # elevated support (paper's feasibility filter)
  "jump_on",
]
FIELDS = ("joint_pos", "joint_vel", "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w")

p = argparse.ArgumentParser()
p.add_argument("--input", default="/work/hdd/bjdf/jgao15/supermimic_official/data/bones_seed_packed")
p.add_argument("--output", default="/work/hdd/bjdf/jgao15/supermimic_official/data/bones_seed_filtered")
args = p.parse_args()
if os.path.exists(args.output):
  raise SystemExit(f"{args.output} exists; remove it first")
t0 = time.time()

ends = np.load(os.path.join(args.input, "motion_ends.npy"))
starts = np.concatenate([[0], ends[:-1]])
names = json.load(open(os.path.join(args.input, "motion_names.json")))
keep = np.array([not any(t in n.lower() for t in TERMS) for n in names])
removed = [n for n, k in zip(names, keep) if not k]
print(f"[filter] {len(names)} clips -> keep {keep.sum()} / remove {len(removed)}", flush=True)

frame_mask = np.repeat(keep, ends - starts)
assert frame_mask.shape[0] == ends[-1]
new_len = (ends - starts)[keep]

tmp = args.output + ".tmp"
shutil.rmtree(tmp, ignore_errors=True)
os.makedirs(tmp)
np.save(os.path.join(tmp, "motion_ends.npy"), np.cumsum(new_len).astype(ends.dtype))
shutil.copy(os.path.join(args.input, "joint_names.json"), tmp)
json.dump([n for n, k in zip(names, keep) if k], open(os.path.join(tmp, "motion_names.json"), "w"))
for f in FIELDS:
  arr = np.load(os.path.join(args.input, f"{f}.npy"), mmap_mode="r")
  out = np.ascontiguousarray(arr[frame_mask])
  np.save(os.path.join(tmp, f"{f}.npy"), out)
  print(f"[filter]   {f}: {out.shape} ({out.nbytes / 1e9:.2f} GB, {time.time() - t0:.0f} s)", flush=True)
  del out

# Spot-check: random kept clips are byte-identical to the source.
new_ends = np.load(os.path.join(tmp, "motion_ends.npy"))
new_starts = np.concatenate([[0], new_ends[:-1]])
src_idx = np.flatnonzero(keep)
rng = np.random.default_rng(0)
a = {f: np.load(os.path.join(args.input, f"{f}.npy"), mmap_mode="r") for f in FIELDS}
b = {f: np.load(os.path.join(tmp, f"{f}.npy"), mmap_mode="r") for f in FIELDS}
for j in rng.choice(len(src_idx), 100, replace=False):
  i = src_idx[j]
  for f in FIELDS:
    assert np.array_equal(a[f][starts[i]:ends[i]], b[f][new_starts[j]:new_ends[j]]), (names[i], f)
json.dump({"terms": TERMS, "source": args.input, "kept": int(keep.sum()), "removed": removed},
          open(os.path.join(tmp, "filter_manifest.json"), "w"))
os.rename(tmp, args.output)
print(f"[filter] DONE {keep.sum()} clips, {int(new_ends[-1])} frames ({new_ends[-1] / 50 / 3600:.1f} h) "
      f"-> {args.output} in {time.time() - t0:.0f} s", flush=True)
