"""Quick CPU export of the 20 real-robot test clips (set 3) without a GPU job.

Why this works: for the tracking task the ONNX action depends only on `obs` (the goal window is part of obs);
the clip baked into policy.onnx only feeds the auxiliary outputs. Checked 2026-12-04: two policy.onnx files
exported for different clips give identical actions (max diff 0), and reference.npz equals the packed slice.
So every clip reuses the validated set-1 policy.onnx (lr25gj5b it319k) and gets its own reference.npz and
deploy_contract.json.

  python export_quick.py                                   -> ~/smo_eval/deploy/motion_list/ (full local export)
  python export_quick.py --refs-only --out deploy/motion_list --packed <your packed BONES-SEED dir>
      only writes reference.npz into the existing clip folders (public repo copy: the BONES-SEED license
      forbids redistributing the motion data, so users regenerate it from their own licensed download)
"""
import argparse, csv, json, os
import numpy as np

HOME = os.path.expanduser("~")
ap = argparse.ArgumentParser()
ap.add_argument("--packed", default="/work/hdd/bjdf/jgao15/supermimic_official/data/bones_seed_packed")
ap.add_argument("--out", default=f"{HOME}/smo_eval/deploy/motion_list")
ap.add_argument("--refs-only", action="store_true", help="only write reference.npz into existing clip folders")
args = ap.parse_args()
D = args.packed
SRC = f"{HOME}/smo_eval/deploy/results_it319k/onnx/playing_recorder_R_003__A285"
OUT = args.out
FIELDS = ["joint_pos", "joint_vel", "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w"]
GROUPS = [
  ("01_walk_jog", "Walking and jogging", [
    ("walk_forward_stop_002__A041_M", "Walk forward -> stop"),
    ("walk_arc_cw_stop_001__A046_M", "Walk on a clockwise arc -> stop"),
    ("walk_backward_stop_003__A038_M", "Walk backward -> stop"),
    ("crouch_walk_forward_and_back_turn_360_to_idle_R_002__A492_M", "Crouch walk forward and back, turn, stand"),
    ("walking_random_direction_R_001__A431", "Random-direction walk"),
    ("jog_forward_stop_002__A039", "Jog forward -> stop")]),
  ("02_balance_squat", "Balance and squats", [
    ("idle_one_foot_left_001__A041_M", "Stand on the left leg"),
    ("reaching_down_002__A034_M", "Reach down to the floor"),
    ("squat_001__A362", "Squat x3")]),
  ("03_crate_sequence", "Crate carrying sequence (actor A160_M, play 10 -> 14 in order)", [
    ("lift_crate_start_003__A160_M", "Bend down and lift crate"),
    ("lift_crate_walk_ff_start_180_R_002__A160_M", "Start walking with crate"),
    ("lift_crate_walk_ff_loop_180_R_002__A160_M", "Walk with crate (loop)"),
    ("lift_crate_walk_ff_stop_180_R_002__A160_M", "Stop walking with crate"),
    ("lift_crate_stop_001__A160_M", "Put crate down, stand up")]),
  ("04_spin_dance", "Spins and dances", [
    ("fancy_spin_R_001__A428", "Fancy slow 360 spin"),
    ("dance_basic_turn_v2_360_R_002__A307_M", "Ballet turn 360 (feet together)"),
    ("dancing_routine_2_003__A026_M", "Dance routine in place"),
    ("macarena_001__A545", "Macarena (small hops, direction changes)")]),
  ("05_airborne", "Airborne challenges (try last)", [
    ("exercise_1_001__A039", "Jumping jacks x3"),
    ("dance_basic_cross_turn_full_R_001__A310_M", "Crossed-leg 360 jump turn")]),
  ("06_showcase", "High-impact showcase (added 2026-12-05)", [
    ("dance_basic_cross_turn_full_R_fast_002__A307", "Fast crossed-leg 360 jump turn"),
    ("high_jump_R_003__A379", "High jump in place"),
    ("say_so_003__A467", "Dance with fast spin and hand twists"),
    ("jog_avoid_bump_spin_270_R_001__A243_M", "Jog and spin to dodge (needs ~6 m)"),
    ("buckets_R_001__A531", "Basketball jump shot"),
    ("throw_ball_002__A008_M", "Ball throws, mimed (29 s)"),
    ("jump_and_land_professional_001__A001", "Professional jump and landing")]),
]

names = json.load(open(f"{D}/motion_names.json"))
idx = {n: i for i, n in enumerate(names)}
ends = np.load(f"{D}/motion_ends.npy")
starts = np.concatenate([[0], ends[:-1]])
arr = {k: np.load(f"{D}/{k}.npy", mmap_mode="r") for k in FIELDS}
if args.refs_only:
  n = 0
  for gdir, _, clips in GROUPS:
    for name, _ in clips:
      n += 1
      i = idx[name]
      d = f"{OUT}/{gdir}/{n:02d}_{name}"
      os.makedirs(d, exist_ok=True)
      np.savez(f"{d}/reference.npz", **{k: np.ascontiguousarray(arr[k][starts[i]:ends[i]], dtype=np.float32) for k in FIELDS})
  print(f"[export_quick] wrote {n} reference.npz under {OUT}")
  raise SystemExit(0)
base_contract = json.load(open(f"{SRC}/deploy_contract.json"))
feat = {r["name"]: r for r in csv.DictReader(open(f"{HOME}/smo_eval/deploy/select/features.csv"))}

os.makedirs(OUT, exist_ok=True)
shared = f"{OUT}/policy.onnx"
if not os.path.exists(shared):
  os.link(f"{SRC}/policy.onnx", shared)
rows, n = [], 0
for gdir, gname, clips in GROUPS:
  for name, label in clips:
    n += 1
    i = idx[name]
    s, e = int(starts[i]), int(ends[i])
    d = f"{OUT}/{gdir}/{n:02d}_{name}"
    os.makedirs(d, exist_ok=True)
    ref = {k: np.ascontiguousarray(arr[k][s:e], dtype=np.float32) for k in FIELDS}
    q = ref["root_quat_w"]
    assert np.isfinite(np.concatenate([v.ravel() for v in ref.values()])).all(), name
    assert np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-3), name
    np.savez(f"{d}/reference.npz", **ref)
    c = dict(base_contract)
    c.update(clip=name, frames=e - s, duration_s=round((e - s) * c["control_dt"], 2), label=label, group=gname,
             policy="lr25gj5b final checkpoint (iteration 319k)",
             onnx_note=("policy.onnx is shared by all clips (hard link to ../../policy.onnx). Use ONLY output "
                        "'actions'. The auxiliary outputs (joint_pos, joint_vel, body_*) and the ONNX metadata "
                        "clip_name/clip_frames belong to the export source clip playing_recorder_R_003__A285; "
                        "build the goal window from this folder's reference.npz as described in obs_goal_part."),
             export="quick CPU export 2026-12-04; stress test pending (job 24998874)")
    json.dump(c, open(f"{d}/deploy_contract.json", "w"), indent=1)
    if os.path.exists(f"{d}/policy.onnx"):
      os.remove(f"{d}/policy.onnx")
    os.link(shared, f"{d}/policy.onnx")
    f = feat[name]
    rows.append({"no": n, "group": gdir, "clip": name, "label": label, "frames": e - s, "dur_s": round((e - s) / 50, 2),
                 "eval_return_nominal": f["norm_return"],
                 "footprint_m": f"{float(f['extent_x']):.1f}x{float(f['extent_y']):.1f}", "path_m": f["path_m"],
                 "root_vmax_mps": f["vmax"], "root_vzmax_mps": f["vzmax"], "pelvis_zmin_m": f["zmin"],
                 "tilt_max_deg": f["tilt_max_deg"], "folder": f"{gdir}/{n:02d}_{name}"})
with open(f"{OUT}/manifest.csv", "w", newline="") as fh:
  w = csv.DictWriter(fh, fieldnames=list(rows[0]))
  w.writeheader()
  w.writerows(rows)
with open(f"{OUT}/README.md", "w") as fh:
  fh.write(
    "# Real-G1 motion list - quick export\n\n"
    "Policy: SuperMimic run lr25gj5b, final checkpoint (iteration 319k). Control at 50 Hz (dt 0.02 s).\n\n"
    "Each clip folder holds `reference.npz` (joint_pos/joint_vel [frames, 29] in `joint_names` order, root pose and "
    "velocities, quaternions wxyz), `deploy_contract.json` (observation layout, PD gains, action scale, heading "
    "alignment, goal window) and `policy.onnx` (one shared file, hard-linked).\n\n"
    "**Use only the ONNX output `actions`.** Its auxiliary outputs belong to another clip; build the 10-frame goal "
    "window (t + 5k) from this folder's `reference.npz`. Keep end-to-end latency <= 20 ms.\n\n"
    "**Status: not yet stress-tested.** Job 24998874 runs the simulation stress test (training DR + noise, +20/40 ms "
    "delay, pushes); drop any clip that falls there before running it on the robot. Its full export (per-clip ONNX, "
    "videos) will land in `~/smo_eval/deploy/set3/export/`.\n\n"
    "| # | folder | what | s | sim return | footprint m |\n|---|---|---|---|---|---|\n")
  for r in rows:
    fh.write(f"| {r['no']} | {r['folder']} | {r['label']} | {r['dur_s']} | {r['eval_return_nominal']} | {r['footprint_m']} |\n")
print(f"[export_quick] {len(rows)} clips -> {OUT}")
