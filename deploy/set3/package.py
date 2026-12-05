"""Group the set-3 deploy export (20 clips) into category folders + manifest.csv + README.md.
  python package.py <results dir> <export dir>
Per clip: policy.onnx, reference.npz, deploy_contract.json (hard links), video.mp4 (web copy) if present."""
import csv, json, os, shutil, sys
R, X = sys.argv[1], sys.argv[2]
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
 ("03_crate_sequence", "Crate carrying sequence (same actor A160_M, play in order)", [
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
]
CONDS = ["nominal", "dr_noise", "dr_noise_delay1", "dr_noise_delay2", "dr_noise_push_light", "dr_noise_push_mjlab"]
res = {c: json.load(open(f"{R}/{c}.json"))["clips"] for c in CONDS if os.path.exists(f"{R}/{c}.json")}
onnx_cl = json.load(open(f"{R}/onnx_closed_loop.json"))["clips"] if os.path.exists(f"{R}/onnx_closed_loop.json") else {}
feat = {r["name"]: r for r in csv.DictReader(open("/u/jgao15/smo_eval/deploy/select/features.csv"))}
def link(src, dst):
    if not os.path.exists(src): return False
    if os.path.exists(dst): os.remove(dst)
    try: os.link(src, dst)
    except OSError: shutil.copy2(src, dst)
    return True
rows, n = [], 0
for gdir, gname, clips in GROUPS:
    for name, label in clips:
        n += 1
        d = os.path.join(X, gdir, f"{n:02d}_{name}"); os.makedirs(d, exist_ok=True)
        for f in ["policy.onnx", "reference.npz", "deploy_contract.json"]:
            if not link(os.path.join(R, "onnx", name, f), os.path.join(d, f)): print("MISSING", name, f)
        link(os.path.join(R, "videos", "web", name + ".mp4"), os.path.join(d, "video.mp4"))
        f = feat[name]
        row = {"no": n, "group": gname, "clip": name, "label": label, "dur_s": f["dur_s"],
               "eval_return_nominal": f["norm_return"], "footprint_m": f"{float(f['extent_x']):.1f}x{float(f['extent_y']):.1f}",
               "path_m": f["path_m"], "root_vmax_mps": f["vmax"], "root_vzmax_mps": f["vzmax"], "pelvis_zmin_m": f["zmin"],
               "tilt_max_deg": f["tilt_max_deg"]}
        if name in onnx_cl:
            o = onnx_cl[name]; row.update(onnx_return=round(o["norm_return_mean"], 3), onnx_falls=o["falls"],
                                          onnx_max_action_diff=f"{o.get('onnx_max_action_diff', float('nan')):.1e}")
        for c, r in res.items():
            if name in r:
                x = r[name]; row[f"{c}_falls"] = f"{x['falls']}/{x['rollouts']}"; row[f"{c}_return"] = round(x["norm_return_mean"], 3)
        dr = res.get("dr_noise", {}).get(name)
        if dr:
            row.update(drift_max_m=round(dr["drift_max_m_max"], 2), peak_force_ratio=dr["peak_force_ratio_max"],
                       peak_force_joints=" ".join(f"{k.split('/')[-1].replace('_joint','')}={v}" for k, v in dr["peak_force_top3"].items()),
                       peak_joint_vel=round(dr["peak_joint_vel_max"], 1))
        rows.append(row)
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(os.path.join(X, "manifest.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
with open(os.path.join(X, "README.md"), "w") as fh:
    fh.write("# Real-G1 test set 3 (20 clips), policy lr25gj5b iteration 319k\n\n"
             "Each clip folder: `policy.onnx` (motion baked in), `reference.npz` (reference used to build the goal window), "
             "`deploy_contract.json` (observation layout, PD gains, action scale, heading alignment), `video.mp4` "
             "(ONNX closed loop in sim; solid = policy, ghost = reference).\n\n"
             "Stress columns in `manifest.csv`: falls out of 128 rollouts per condition (training DR + noise, +20/40 ms delay, pushes).\n"
             "Known limits: end-to-end latency must stay <= 20 ms; no object mass was simulated for the crate clips; "
             "play the crate clips 10-14 in order (seams need blending, not validated).\n\n")
    for gdir, gname, clips in GROUPS:
        fh.write(f"## {gdir} - {gname}\n\n| # | clip | what | s | falls dr_noise | falls 20 ms | falls 40 ms |\n|---|---|---|---|---|---|---|\n")
        for r in rows:
            if r["group"] == gname:
                fh.write(f"| {r['no']} | {r['clip']} | {r['label']} | {r['dur_s']} | {r.get('dr_noise_falls','-')} | "
                         f"{r.get('dr_noise_delay1_falls','-')} | {r.get('dr_noise_delay2_falls','-')} |\n")
        fh.write("\n")
print(f"[package] {len(rows)} clips -> {X}")
