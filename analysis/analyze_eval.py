"""Summarize BONES-SEED eval results.json files on the report's clip subsets.

  python analyze_eval.py <results.json> [<results.json> ...] > summary.json

Subsets (name filters, see .../eval/boneseed_d3chonww/filter_terms.json):
  all    all 142,218 packed clips
  paper  the 8 terms the paper names (App. E)
  broad  paper terms + obvious terrain/object terms (report's "filtered set", 129,258 clips)
  train  broad + "jump_on" = the H200 run's training set bones_seed_filtered (129,188 clips)
Also: fall categories on the broad set (as in the report), return histogram, per-term reward shares,
and overlap of falls with the 216 infeasible references found in the 2026-11-23 failure study.
"""
import csv
import json
import sys

import numpy as np

EV = "/work/hdd/bjdf/jgao15/supermimic_official/eval/boneseed_d3chonww"
T = json.load(open(f"{EV}/filter_terms.json"))
SETS = {"paper": T["paper_terms"], "broad": T["broad_terms"], "train": T["broad_terms"] + ["jump_on"]}
INFEAS = set()
for r in csv.DictReader(open(f"{EV}/failure_features.csv")):
  if r["failed"] == "True" and float(r["longest_air_s"]) > 0.8:
    INFEAS.add(r["name"])
W = {"motion_global_root_pos": 0.5, "motion_global_root_ori": 0.5, "motion_body_pos": 1, "motion_body_ori": 1,
     "motion_body_lin_vel": 1, "motion_body_ang_vel": 1, "action_rate_l2": 1, "joint_limit": 1}


def cat(n: str) -> str:
  n = n.lower()
  if "handstand" in n:
    return "Handstands"
  if any(t in n for t in ["flip", "roll", "cartwheel", "somersault", "tumble"]):
    return "Flips, rolls, cartwheels"
  if "jump_on" in n:
    return "Jumps onto raised surfaces"
  return "Other motions"


def stats(cl):
  r = np.array([c["norm_return"] for c in cl])
  full = np.array([c["full_steps"] for c in cl])
  return {"kept": len(cl), "mean": round(float(r.mean()), 4), "pooled": round(float((r * full).sum() / full.sum()), 4),
          "falls": int(sum(c["failed"] for c in cl))}


out = {}
for path in sys.argv[1:]:
  d = json.load(open(path))
  clips = d["clips"]
  keep = {k: [c for c in clips if not any(t in c["name"].lower() for t in ts)] for k, ts in SETS.items()}
  s = {"all": stats(clips), **{k: stats(v) for k, v in keep.items()}}
  b = keep["broad"]
  fb = [c for c in b if c["failed"]]
  rem = {}
  for c in fb:
    rem[cat(c["name"])] = rem.get(cat(c["name"]), 0) + 1
  edges = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
  r = np.array([c["norm_return"] for c in b])
  hist = [{"b": "<0.60", "n": int((r < 0.60).sum())}] + [
    {"b": f"{e:.2f}", "n": int(((r >= e) & (r < (edges[i + 1] if i + 1 < len(edges) else 9))).sum())}
    for i, e in enumerate(edges)]
  steps = np.array([c["steps"] for c in b])
  terms = {k: round(float(sum(c["terms"][k] * c["steps"] for c in b) / steps.sum()), 4) for k in W}
  # group fall counts (all clips), name minus the take suffix "__A123[_M]"
  groups = {}
  for c in clips:
    g = c["name"].split("__")[0]
    g = g.rsplit("_", 1)[0] if g.rsplit("_", 1)[-1].isdigit() else g
    t = groups.setdefault(g, [0, 0])
    t[0] += c["failed"]
    t[1] += 1
  top = sorted(groups.items(), key=lambda kv: -kv[1][0])[:12]
  out[path] = {
    "run": d.get("run"), "checkpoint": d.get("checkpoint"), "eval_minutes": round(d.get("eval_seconds", 0) / 60, 1),
    "sets": s, "remaining": rem, "hist": hist, "terms": terms, "share_ge_095": round(float((r >= 0.95).mean()), 4),
    "train_falls_names": sorted(c["name"] for c in keep["train"] if c["failed"]),
    "broad_falls_infeasible_ref": sum(c["name"] in INFEAS for c in fb),
    "top_groups": [{"g": g, "fails": v[0], "clips": v[1], "filtered": any(t in g.lower() for t in SETS["broad"])}
                   for g, v in top],
  }
json.dump(out, sys.stdout, indent=1)
