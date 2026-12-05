"""Add the set-3 stress-test results to a motion_list folder (manifest.csv columns, README status and table,
deploy_contract.json "stress" field). Works on the local full export and on the public repo copy.

  python finalize_motion_list.py ~/smo_eval/deploy/motion_list ~/SuperMimic_reproduce/deploy/motion_list
"""
import csv, glob, json, os, re, sys

RES = os.path.expanduser("~/smo_eval/deploy/set3/results")
CONDS = [("nominal", "nominal"), ("dr_noise", "dr_noise"), ("dr_noise_delay1", "delay20ms"),
         ("dr_noise_delay2", "delay40ms"), ("dr_noise_push_light", "push_light"), ("dr_noise_push_mjlab", "push_strong")]
res = {c: json.load(open(f"{RES}/{c}.json"))["clips"] for c, _ in CONDS}
cl_path = f"{RES}/onnx_closed_loop.json"
cl = json.load(open(cl_path))["clips"] if os.path.exists(cl_path) else {}
tot = {k: (sum(v["falls"] for v in res[c].values()), sum(v["rollouts"] for v in res[c].values())) for c, k in CONDS}
STATUS = (f"**Simulation stress test done (job 24998874, 2026-12-04):** 128 rollouts per clip and condition. "
          f"0 falls under nominal physics, training randomization + sensor noise, +20 ms delay, light and strong pushes "
          f"({sum(tot[k][1] for k in tot if k != 'delay40ms'):,} runs). +40 ms delay: {tot['delay40ms'][0]}/{tot['delay40ms'][1]} "
          f"falls, so keep end-to-end latency <= 20 ms. Columns `falls_*` / `ret_*` in `manifest.csv`.")

for d in sys.argv[1:]:
  d = os.path.expanduser(d)
  rows = list(csv.DictReader(open(f"{d}/manifest.csv")))
  for r in rows:
    n = r["clip"]
    for c, k in CONDS:
      r[f"falls_{k}"] = f"{res[c][n]['falls']}/{res[c][n]['rollouts']}"
      r[f"ret_{k}"] = round(res[c][n]["norm_return_mean"], 3)
    r["peak_joint_vel_dr_noise"] = round(res["dr_noise"][n]["peak_joint_vel_max"], 1)
    r["steps_near_torque_limit_pct_dr_noise"] = round(res["dr_noise"][n]["steps_any_force_gt95pct_mean"], 1)
    if n in cl:
      r["onnx_closed_loop_ret"] = round(cl[n]["norm_return_mean"], 3)
  keys = list(dict.fromkeys(k for r in rows for k in r))
  with open(f"{d}/manifest.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
  t = open(f"{d}/README.md").read()
  t = re.sub(r"\*\*Status: not yet stress-tested\.\*\*[^\n]*\n(?:[^\n]+\n)*?\n", STATUS + "\n\n", t)
  if "Simulation stress test done" not in t:
    t = t.replace("| # | folder |", STATUS + "\n\n| # | folder |", 1)
  # table: add falls at 20 ms / 40 ms
  lines = t.split("\n")
  out = []
  for ln in lines:
    if ln.startswith("| # | folder |") and "40 ms" not in ln:
      ln += " falls <=20 ms | falls 40 ms |"
    elif ln.startswith("|---|---|---|---|---|---|") and ln.count("|") == 7:
      ln += "---|---|"
    elif re.match(r"\| \d+ \| ", ln) and ln.count("|") == 7:
      no = int(ln.split("|")[1])
      n = rows[no - 1]["clip"]
      f20 = sum(res[c][n]["falls"] for c, k in CONDS if k != "delay40ms")
      ln += f" {f20}/640 | {res['dr_noise_delay2'][n]['falls']}/128 |"
    out.append(ln)
  open(f"{d}/README.md", "w").write("\n".join(out))
  for p in glob.glob(f"{d}/0*/*/deploy_contract.json"):
    c = json.load(open(p))
    n = c["clip"]
    c["stress_test"] = {k: f"{res[cc][n]['falls']}/{res[cc][n]['rollouts']} falls" for cc, k in CONDS}
    if "export" in c:
      c["export"] = c["export"].replace("; stress test pending (job 24998874)", "; stress-tested (job 24998874)")
    json.dump(c, open(p, "w"), indent=1)
  print(f"[finalize] {d}: {len(rows)} clips, closed loop {'yes' if cl else 'pending'}")
