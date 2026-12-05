"""Build the set-3 report page (page/index.html + page/videos/) from the job results.
  python build_page.py
"""
import csv, json, os, shutil

H = os.path.expanduser("~/smo_eval/deploy/set3")
RDIRS = [os.path.expanduser(f"~/smo_eval/deploy/{d}/results") for d in ("set3", "set4")]
OUT = f"{H}/page"
CONDS = [("nominal", "Nominal", "benchmark setting"),
         ("dr_noise", "Randomization + noise", "friction, CoM, encoder bias, sensor noise"),
         ("dr_noise_delay1", "+ 20 ms delay", "one control step"),
         ("dr_noise_delay2", "+ 40 ms delay", "two control steps"),
         ("dr_noise_push_light", "+ light pushes", "±0.3 m/s every 2–4 s"),
         ("dr_noise_push_mjlab", "+ strong pushes", "±0.5 m/s every 1–3 s")]
GROUPS = {"01_walk_jog": "Walk & jog", "02_balance_squat": "Balance & squat", "03_crate_sequence": "Crate carry",
          "04_spin_dance": "Spin & dance", "05_airborne": "Airborne", "06_showcase": "Showcase"}
res = {c: {} for c, _, _ in CONDS}
cl, vids = {}, {}
for R in RDIRS:  # merge test sets 3 and 4
  for c, _, _ in CONDS:
    if os.path.exists(f"{R}/{c}.json"):
      res[c].update(json.load(open(f"{R}/{c}.json"))["clips"])
  if os.path.exists(f"{R}/onnx_closed_loop.json"):
    cl.update(json.load(open(f"{R}/onnx_closed_loop.json"))["clips"])
  for v in (os.listdir(f"{R}/videos/web") if os.path.isdir(f"{R}/videos/web") else []):
    vids[v[:-4]] = f"{R}/videos/web/{v}"
man = list(csv.DictReader(open(f"{H}/../motion_list/manifest.csv")))
os.makedirs(f"{OUT}/videos", exist_ok=True)
clips = []
for m in man:
  n = m["clip"]
  if not all(n in res[c] for c, _, _ in CONDS):
    print(f"[page] skip {n}: no stress results yet")
    continue
  v = vids.get(n, "")
  has_v = bool(v) and os.path.exists(v)
  if has_v:
    shutil.copy2(v, f"{OUT}/videos/{n}.mp4")
  dn = res["dr_noise"][n]
  top = sorted(dn["peak_force_top3"].items(), key=lambda kv: -kv[1])[0]
  clips.append({
    "id": n, "no": int(m["no"]), "group": GROUPS[m["group"]], "label": m["label"], "dur": float(m["dur_s"]),
    "ret": float(m["eval_return_nominal"]), "fp": m["footprint_m"], "path": float(m["path_m"]),
    "zmin": float(m["pelvis_zmin_m"]), "vmax": float(m["root_vmax_mps"]), "video": has_v,
    "sat": round(dn["steps_any_force_gt95pct_mean"], 1), "satJoint": top[0].split("/")[-1].replace("_joint", "").replace("_", " "),
    "qd": round(dn["peak_joint_vel_max"], 1), "drift": round(dn["drift_max_m_max"], 2),
    "onnx": ({"ret": round(cl[n]["norm_return_mean"], 3), "falls": cl[n]["falls"],
              "act": cl[n]["onnx_max_action_diff"], "obs": cl[n]["onnx_max_obs_diff"], "yaw": cl[n]["imu_yaw_offset"]}
             if n in cl else None),
    "cells": [[res[c][n]["falls"], round(res[c][n]["norm_return_mean"], 3), round(res[c][n]["drift_max_m_mean"], 2)]
              for c, _, _ in CONDS],
  })
tot = [[sum(c["cells"][j][0] for c in clips), sum(res[k][c["id"]]["rollouts"] for c in clips)] for j, (k, _, _) in enumerate(CONDS)]
data = {"clips": clips, "conds": [[a, b] for _, a, b in CONDS], "totals": tot,
        "onnxMaxAct": max((c["onnx"]["act"] for c in clips if c["onnx"]), default=None),
        "onnxMaxObs": max((c["onnx"]["obs"] for c in clips if c["onnx"]), default=None)}
tpl = open(f"{H}/page_template.html").read()
page = tpl.replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
open(f"{OUT}/index.html", "w").write(page)
# standalone copy for GitHub Pages (docs/set3_report/): full document skeleton, same videos/ layout
DOCS = os.path.expanduser("~/SuperMimic_reproduce/docs/set3_report")
os.makedirs(f"{DOCS}/videos", exist_ok=True)
head = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n')
body = page.replace('<meta name="claude:viewport-fit-sides" content="cover">\n', '')
i = body.index('</style>') + len('</style>')
open(f"{DOCS}/index.html", "w").write(head + body[:i] + "\n</head>\n<body>\n" + body[i:] + "\n</body>\n</html>\n")
for c in clips:
  if c["video"]:
    shutil.copy2(f"{OUT}/videos/{c['id']}.mp4", f"{DOCS}/videos/{c['id']}.mp4")
print(f"[page] {len(clips)} clips, videos {sum(c['video'] for c in clips)}, closed loop {len(cl)}, totals {tot}")
