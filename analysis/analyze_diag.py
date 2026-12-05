"""Analysis of the 2026-11-26 diagnosis job (~/smo_eval/diag) -> diag/analysis.json (+ per-failure CSVs).

 A  aligned benchmark with App. E applied to EVERY clip (diag/appE_all.csv), for d3chonww it68k, lr25gj5b it100k/it319k
 B  checkpoint sweep v25 … v319 on diag/eval_packed (all known failures + 1000 passing controls)
 C  step 2: earliest deviation + motion phase of each failure (diag_v319.npz, diag_v100.npz)
 D  step 3b: world-model 8-step open-loop error before the deviation vs earlier segments / passing clips
"""

import csv
import json
import os

import mujoco
import numpy as np
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML

H = os.path.expanduser("~/smo_eval")
D = f"{H}/diag"
EV = "/work/hdd/bjdf/jgao15/supermimic_official/eval/boneseed_d3chonww"
ALIGNED = json.load(open(f"{H}/appE/aligned_name_keywords.json"))["keywords"]
OURS = json.load(open(f"{EV}/filter_terms.json"))["broad_terms"] + ["jump_on"]
in_aligned = lambda n: not any(k in n.lower() for k in ALIGNED)  # noqa: E731
in_train = lambda n: not any(k in n.lower() for k in OURS)  # noqa: E731
GROUPS = [("side rolls", ["side_roll"]), ("flips", ["flip_"]), ("fire-in-the-hole", ["fire_in_the_hole"]),
          ("crossed legs", ["cross"]), ("lying/standing up", ["lying", "stand_up", "lie_"]),
          ("broad jumps", ["broad_jump"]), ("dance routine", ["dancing_routine"])]


def group(n):
  n = n.lower()
  for k, ts in GROUPS:
    if any(t in n for t in ts):
      return k
  return "all other"


TRAIN_GROUPS = ["handstand", "cartwheel", "monkey_jump", "safety_roll", "side_roll", "flip_", "high_jump",
                "jump_to_shoulder_roll", "kneeling", "lying"]
out = {}

# ---------------- A: aligned benchmark with full App. E ----------------
E = {r["name"]: r for r in csv.DictReader(open(f"{D}/appE_all.csv"))}
flag = {n: r["appE"] == "True" for n, r in E.items()}
A = [n for n in E if in_aligned(n)]
F = {n for n in A if not flag[n]}
out["A_sets"] = {
  "all": len(E), "appE_flagged_all": sum(flag.values()), "aligned_names": len(A),
  "appE_flagged_in_aligned": len(A) - len(F), "final": len(F),
  "final_in_train": sum(in_train(n) for n in F),
  "paper": {"names": 129667, "appE_removed": 153, "final": 129514},
  "flag_kinds_in_aligned": {k: sum(E[n][k] == "True" for n in A)
                            for k in ["appE_elevated", "appE_penetration", "appE_floating_feet"]},
}
full = {"d3chonww_it68k": f"{EV}/results.json",
        "lr25gj5b_it100k": f"{H}/boneseed_lr25gj5b_it100k/results.json",
        "lr25gj5b_it319k": f"{H}/boneseed_lr25gj5b_it319k/results.json"}
R = {k: {c["name"]: c for c in json.load(open(p))["clips"]} for k, p in full.items()}
bench = {}
for k, C in R.items():
  fails = sorted(n for n in F if C[n]["failed"])
  g = {}
  for n in fails:
    g[group(n)] = g.get(group(n), 0) + 1
  bench[k] = {"fails": len(fails), "fails_trained_on": sum(in_train(n) for n in fails),
              "mean_return": round(float(np.mean([C[n]["norm_return"] for n in F])), 4),
              "groups": g, "fail_names": fails}
out["A_bench"] = bench

# ---------------- B: checkpoint sweep ----------------
ev_names = [x.strip() for x in open(f"{D}/eval_names.txt") if x.strip()]
any_fail = set().union(*({n for n, c in C.items() if c["failed"]} for C in R.values()))
controls = [n for n in ev_names if n not in any_fail]
sweep = {}
its = {"v25": 25, "v50": 50, "v100": 100, "v150": 150, "v200": 200, "v250": 250, "v300": 300, "v319": 319}
for v, it in its.items():
  if v == "v100":
    C = R["lr25gj5b_it100k"]
  elif v == "v319":
    C = R["lr25gj5b_it319k"]
  else:
    C = {c["name"]: c for c in json.load(open(f"{D}/ckpt_eval/{v}.json"))["clips"]}
  sub = [n for n in ev_names if n in C]
  fl = {n for n in sub if C[n]["failed"]}
  ctrl_f = sum(n in fl for n in controls)
  tg = {}
  for key in TRAIN_GROUPS:
    m = [n for n in sub if key in n.lower() and in_train(n)]
    tg[key] = [sum(n in fl for n in m), len(m)]
  sweep[v] = {
    "iteration_k": it, "hours_h200": round(it / 320 * 9.77, 2),
    "aligned_fails_known": sum(n in F for n in fl),
    "train_fails_known": sum(in_train(n) for n in fl),
    "controls_failed": [ctrl_f, len(controls)],
    "aligned_fails_est": round(sum(n in F for n in fl)
                               + ctrl_f / max(1, len(controls)) * (len(F) - len(F & set(sub)) + 0), 1),
    "train_groups": tg,
    "mean_return_controls": round(float(np.mean([C[n]["norm_return"] for n in controls])), 4),
  }
out["B_sweep"] = sweep
out["B_note"] = ("eval subset = every clip failing in d3chonww/it100k/it319k (train or aligned names) + 1000 passing "
                 "controls; a clip that fails only at an early checkpoint is seen only through the controls -> "
                 "aligned_fails_est adds control_fail_rate x unseen aligned clips")

# ---------------- C + D: diagnosis rollouts ----------------
m = mujoco.MjModel.from_xml_path(str(G1_XML))
dat = mujoco.MjData(m)
gid = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g): g for g in range(m.ngeom)}
col = [g for n, g in gid.items() if n and n.endswith("_collision")]
rad = np.array([m.geom_size[g][0] for g in col])
half = np.array([m.geom_size[g][1] if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0 for g in col])
cn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in col]
FEET = [i for i, n in enumerate(cn) if "foot" in n]
HANDS = [i for i, n in enumerate(cn) if "hand" in n or "wrist" in n or "elbow" in n]
KNEES = [i for i, n in enumerate(cn) if "shin" in n or "thigh" in n]
BODY = [i for i, n in enumerate(cn) if any(s in n for s in ("pelvis", "torso", "head", "hip"))]


def low(qpos):
  """lowest point per collision geom for frames qpos [T, 36] -> [T, ngeom]"""
  o = np.zeros((len(qpos), len(col)))
  for t, q in enumerate(qpos):
    dat.qpos[:] = q
    mujoco.mj_kinematics(m, dat)
    o[t] = dat.geom_xpos[col, 2] - rad - np.abs(dat.geom_xmat[col, 8]) * half
  return o


def up(q):  # wxyz -> pelvis z-axis . world z
  return 1 - 2 * (q[..., 4] ** 2 + q[..., 5] ** 2)


DT = 0.02
WM = ["root_z", "root_pos", "tilt_gz", "joint_pos_rmse", "joint_vel_rmse", "root_linvel"]
diag_out = {}
for v in ["v319", "v100"]:
  d = np.load(f"{D}/diag_{v}.npz")
  names, L, fs = [str(x) for x in d["names"]], d["lengths"], d["fail_step"]
  rq, fq, zerr, vz, wm = d["robot_qpos"], d["ref_qpos"], d["z_err"], d["vz"], d["wm_err"].astype(np.float32)
  C = R["lr25gj5b_it319k" if v == "v319" else "lr25gj5b_it100k"]
  agree = sum((fs[i] >= 0) == C[n]["failed"] for i, n in enumerate(names) if n in C)
  rows = []
  base_pass = []
  for i, n in enumerate(names):
    l = int(L[i])
    if fs[i] < 0:  # passing clip: WM error baseline (k = 8)
      if l > 20:
        base_pass.append(np.nanmedian(wm[i, : l - 8, 7], 0))
      continue
    f = int(fs[i]) - 1  # index of the last recorded state before the terminating step
    f = min(f, l - 1)
    tilt = np.abs(up(rq[i, : f + 1]) - up(fq[i, : f + 1]))
    dev = np.maximum(np.abs(zerr[i, : f + 1]) / 0.25, tilt / 0.8)
    ok = np.nonzero(dev[:f] < 0.3)[0]
    tdev = int(ok[-1]) + 1 if len(ok) else 0  # onset: last on-track step before failure
    a, b = max(0, tdev - 25), min(l, f + 5)
    lr, lf = low(rq[i, a:b]), low(fq[i, a:b])
    j = tdev - a
    w0, w1 = max(0, j - 15), min(len(lf), j + 10)  # -0.3 s … +0.2 s around the onset
    ref_feet = lf[:, FEET].min(1)
    ref_hand = lf[:, HANDS].min(1)
    ref_knee = lf[:, KNEES].min(1)
    ref_pz = fq[i, a:b, 2]
    air_before = (ref_feet[w0:j + 1] > 0.03).mean() > 0.5
    air_after = (ref_feet[j:w1] > 0.03).mean() > 0.5
    if tdev * DT < 0.4:
      phase = "initial pose / support"
    elif (ref_hand[w0:w1] < 0.04).any() and ref_pz[j] > 0.25:
      phase = "hand support"
    elif ref_pz[w0:w1].min() < 0.5 and ref_pz[min(w1, len(ref_pz)) - 1] - ref_pz[w0] > 0.12:
      phase = "getting up"
    elif not air_before and air_after:
      phase = "takeoff"
    elif air_before and not air_after:
      phase = "landing"
    elif air_before and air_after:
      phase = "flight"
    elif ref_pz[j] < 0.5 or (ref_knee[w0:w1] < 0.04).any():
      phase = "low posture (kneel / lie)"
    else:
      phase = "upright stance"
    # robot contacts at onset vs reference
    rob_feet = lr[:, FEET].min(1)
    # WM error (k = 8) just before the onset vs the clip's early part and vs passing clips
    pre = wm[i, max(0, tdev - 25): tdev + 1, 7]
    early = wm[i, : max(1, tdev - 50), 7]
    row = {
      "name": n, "fail_s": round(fs[i] * DT, 2), "fail_term": str(d["fail_term"][i]), "onset_s": round(tdev * DT, 2),
      "lead_s": round((f + 1 - tdev) * DT, 2), "phase": phase,
      "aligned_final": n in F, "in_train": in_train(n), "group": group(n),
      "ref_pelvis_z_onset": round(float(ref_pz[j]), 3), "ref_vz_onset": round(float(vz[i, tdev, 1]), 2),
      "robot_vz_onset": round(float(vz[i, tdev, 0]), 2),
      "z_err_at_fail": round(float(zerr[i, f]), 3),
      "ref_feet_low_cm": round(100 * float(ref_feet[j]), 1), "robot_feet_low_cm": round(100 * float(rob_feet[j]), 1),
      "ref_hand_low_cm": round(100 * float(ref_hand[j]), 1),
    }
    for mi, mn in enumerate(WM):
      row[f"wm8_{mn}_pre"] = float(np.nanmedian(pre[:, mi])) if len(pre) else np.nan
      row[f"wm8_{mn}_early"] = float(np.nanmedian(early[:, mi])) if len(early) else np.nan
      row[f"wm8_{mn}_max_pre"] = float(np.nanmax(pre[:, mi])) if len(pre) else np.nan
    rows.append(row)
  base_pass = np.array(base_pass)
  with open(f"{D}/failures_{v}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  ph = {}
  for r in rows:
    ph.setdefault(r["phase"], []).append(r)
  wm_sum = {}
  for mi, mn in enumerate(WM):
    pre_ = np.array([r[f"wm8_{mn}_pre"] for r in rows])
    ear_ = np.array([r[f"wm8_{mn}_early"] for r in rows])
    wm_sum[mn] = {"passing_median": round(float(np.nanmedian(base_pass[:, mi])), 4),
                  "fail_early_median": round(float(np.nanmedian(ear_)), 4),
                  "fail_pre_onset_median": round(float(np.nanmedian(pre_)), 4),
                  "frac_pre_gt_2x_early": round(float(np.nanmean(pre_ > 2 * ear_)), 3)}
  diag_out[v] = {
    "clips": len(names), "failed": int((fs >= 0).sum()), "agree_with_full_eval": [agree, sum(n in C for n in names)],
    "phases": {k: {"n": len(x), "median_lead_s": round(float(np.median([r["lead_s"] for r in x])), 2),
                   "examples": [r["name"] for r in x[:6]]} for k, x in sorted(ph.items(), key=lambda t: -len(t[1]))},
    "phases_aligned_final": {k: sum(r["aligned_final"] for r in x) for k, x in ph.items()},
    "lead_s_median": round(float(np.median([r["lead_s"] for r in rows])), 2),
    "wm8": wm_sum,
  }
out["CD_diag"] = diag_out
json.dump(out, open(f"{D}/analysis.json", "w"), indent=1, default=lambda o: o.item())
print(json.dumps({k: v for k, v in out.items() if k != "A_bench"}, indent=1, default=lambda o: o.item()))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "fail_names"} for k, v in out["A_bench"].items()},
                 indent=1))
