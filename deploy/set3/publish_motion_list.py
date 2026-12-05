"""Build the public copy of the real-robot motion list (deploy/motion_list/ in this repo).

The BONES-SEED license forbids redistributing the motion data (any portion, including retargeted or array
versions), and a released model must not contain extractable data. So the public copy has:
  policy.onnx                    policy-only graph (input obs, output actions): the motion tables the mjlab deploy
                                 wrapper bakes in are removed, run-path metadata dropped; actions are identical
  <group>/<NN_clip>/deploy_contract.json   interface spec per clip (no motion data)
  manifest.csv, README.md
and no reference.npz: users regenerate them with
  python deploy/set3/export_quick.py --refs-only --out deploy/motion_list --packed <licensed packed BONES-SEED>

  python deploy/set3/publish_motion_list.py [--src ~/smo_eval/deploy/motion_list] [--out deploy/motion_list]
"""
import argparse, glob, json, os, shutil, sys

import numpy as np
import onnx
from onnx import utils

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--src", default=os.path.expanduser("~/smo_eval/deploy/motion_list"), help="full local export")
ap.add_argument("--out", default=os.path.join(HERE, "..", "motion_list"))
ap.add_argument("--ort-path", default=os.path.expanduser("~/smo_eval/pylib"))
args = ap.parse_args()
src, out = os.path.abspath(args.src), os.path.abspath(args.out)
ATTR = ("Training data includes Motion Data by Bones Studio (https://bones.studio/). Use of the underlying "
        "dataset is subject to the BONES Motion Capture Dataset License Agreement.")

# 1. policy-only ONNX
m = onnx.load(os.path.join(src, "policy.onnx"))
sub = utils.Extractor(m).extract_model([i.name for i in m.graph.input], ["actions"])
used = {n for node in sub.graph.node for n in node.input}
sub.graph.ClearField("input")
sub.graph.input.extend([i for i in m.graph.input if i.name in used])
meta = {p.key: p.value for p in m.metadata_props}
del sub.metadata_props[:]
for k, v in meta.items():
  if k not in {"run_path", "checkpoint", "clip_name", "clip_frames"}:
    sub.metadata_props.add(key=k, value=v)
sub.metadata_props.add(key="note", value="SuperMimic run lr25gj5b, iteration 319k. " + ATTR)
assert not [t.name for t in sub.graph.initializer if t.name.startswith("_")], "motion tables left"
onnx.checker.check_model(sub)
os.makedirs(out, exist_ok=True)
onnx.save(sub, os.path.join(out, "policy.onnx"))

sys.path.insert(0, args.ort_path)
try:
  import onnxruntime as ort
  a = ort.InferenceSession(os.path.join(src, "policy.onnx"), providers=["CPUExecutionProvider"])
  b = ort.InferenceSession(os.path.join(out, "policy.onnx"), providers=["CPUExecutionProvider"])
  x = np.random.default_rng(0).normal(size=(1, 1570)).astype(np.float32)
  d = np.abs(a.run(["actions"], {"obs": x, "time_step": np.zeros((1, 1), np.float32)})[0]
             - b.run(["actions"], {"obs": x})[0]).max()
  assert d == 0, d
  print("[publish] policy-only ONNX: identical actions")
except ImportError:
  print("[publish] onnxruntime not found; skipped the action check")

# 2. contracts (interface only), manifest
for c_path in sorted(glob.glob(os.path.join(src, "0*", "*", "deploy_contract.json"))):
  rel = os.path.relpath(os.path.dirname(c_path), src)
  c = json.load(open(c_path))
  c["onnx_inputs"] = {"obs": c["onnx_inputs"]["obs"]}
  c["onnx_file"] = "../../policy.onnx (shared by all clips; policy-only: input obs, output actions)"
  c.pop("onnx_note", None)
  c["reference_file"] = ("reference.npz (joint_pos, joint_vel, root_pos_w, root_quat_w wxyz, root_lin_vel_w, "
                         "root_ang_vel_w; 50 Hz) - NOT distributed (BONES-SEED license); generate it with "
                         "deploy/set3/export_quick.py --refs-only from your own licensed copy")
  c["export"] = "public copy 2026-12-04"
  c["attribution"] = ATTR
  os.makedirs(os.path.join(out, rel), exist_ok=True)
  json.dump(c, open(os.path.join(out, rel, "deploy_contract.json"), "w"), indent=1)
shutil.copy2(os.path.join(src, "manifest.csv"), os.path.join(out, "manifest.csv"))

# 3. README
rows = list(__import__("csv").DictReader(open(os.path.join(out, "manifest.csv"))))
with open(os.path.join(out, "README.md"), "w") as fh:
  fh.write(
    "# Real-G1 motion list (20 clips)\n\n"
    "Test set for a real Unitree G1 with the SuperMimic policy of run lr25gj5b (iteration 319k), 50 Hz control.\n\n"
    "- `policy.onnx`: policy only. Input `obs` (1, 1570) float32 = term-major proprio history 10 x 93 + goal 640; "
    "output `actions` (1, 29). Motor target = default_joint_pos + action_scale * action (PD).\n"
    "- `<group>/<NN_clip>/deploy_contract.json`: observation layout, PD gains, action scale, heading alignment and "
    "how to build the 10-frame goal window (t + 5k) from the clip's reference.\n"
    "- `reference.npz` is **not included**: the BONES-SEED license forbids redistributing its motion data. With your "
    "own licensed copy (Hugging Face `bones-studio/seed`, G1 retargets, packed with `delta/pack_boneseed.py`), run\n"
    "  `python deploy/set3/export_quick.py --refs-only --out deploy/motion_list --packed <packed dir>`.\n\n"
    "Keep end-to-end latency <= 20 ms (40 ms fell in simulation). The crate clips 10-14 are one sequence; "
    "no object mass was simulated.\n\n" + ATTR + "\n\n"
    "| # | folder | what | s | sim return | footprint m |\n|---|---|---|---|---|---|\n")
  for r in rows:
    fh.write(f"| {r['no']} | {r['folder']} | {r['label']} | {r['dur_s']} | {r['eval_return_nominal']} | {r['footprint_m']} |\n")
print(f"[publish] {len(rows)} clips -> {out}")
