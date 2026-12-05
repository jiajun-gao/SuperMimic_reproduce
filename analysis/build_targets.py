"""Clip lists for the 2026-11-26 diagnosis job (run on the login node after the it100k eval).

  eval_names.txt  (step 3a, checkpoint sweep): every clip that failed in any eval (d3chonww it68k, lr25gj5b it100k,
                  it319k) inside our training set OR the aligned (SONIC + box) name set, plus 1000 random passing
                  clips of the aligned & training set (seed 0) as a control.
  diag_names.txt  (steps 2 + 3b, rollouts + world-model check): it319k training-set failures, it100k aligned
                  failures (<= 120), the plan's named targets (monkey jumps, cartwheels failed / passed by d3chonww,
                  side rolls, flips, dance V001), 30 passing controls.
  video_names.txt clips to render (subset of diag_names).
"""

import json
import os
import random
import sys

H = os.path.expanduser("~/smo_eval")
EV = "/work/hdd/bjdf/jgao15/supermimic_official/eval/boneseed_d3chonww"
OURS = json.load(open(f"{EV}/filter_terms.json"))["broad_terms"] + ["jump_on"]
ALIGNED = json.load(open(f"{H}/appE/aligned_name_keywords.json"))["keywords"]
in_train = lambda n: not any(k in n.lower() for k in OURS)  # noqa: E731
in_aligned = lambda n: not any(k in n.lower() for k in ALIGNED)  # noqa: E731

res = {"d3chonww": f"{EV}/results.json", "it319k": f"{H}/boneseed_lr25gj5b_it319k/results.json",
       "it100k": f"{H}/boneseed_lr25gj5b_it100k/results.json"}
R = {k: json.load(open(p))["clips"] for k, p in res.items() if os.path.exists(p)}
print("results:", {k: len(v) for k, v in R.items()})
names = [c["name"] for c in R["it319k"]]
failed = {k: {c["name"] for c in v if c["failed"]} for k, v in R.items()}

any_fail = set().union(*failed.values())
ev = sorted(n for n in any_fail if in_train(n) or in_aligned(n))
random.seed(0)
pool = [n for n in names if in_train(n) and in_aligned(n) and n not in any_fail]
ev += random.sample(pool, 1000)
print("eval_names", len(ev))

diag = [n for n in names if n in failed["it319k"] and in_train(n)]
if "it100k" in failed:
  f100 = [n for n in names if n in failed["it100k"] and in_aligned(n)]
  random.seed(1)
  diag += random.sample(f100, min(120, len(f100)))
d3 = failed["d3chonww"]
pick = lambda key, cond, k: [n for n in names if key in n.lower() and cond(n)][:k]  # noqa: E731
diag += pick("monkey_jump", lambda n: True, 6)
diag += pick("cartwheel", lambda n: n in d3, 6) + pick("cartwheel", lambda n: n not in d3, 6)
diag += pick("side_roll", lambda n: n in d3, 4) + pick("flip_", lambda n: n in d3, 4)
diag += pick("dancing_routine_v001", lambda n: True, 4)
diag += random.sample(pool, 30)
diag = list(dict.fromkeys(diag))
print("diag_names", len(diag))

# App. E flags of every aligned-name failure (computed on the fly for clips not checked yet)
import csv, glob, subprocess  # noqa: E402
def load_E():
  E = {}
  for f in glob.glob(f"{H}/appE/appE_*.csv"):
    for r in csv.DictReader(open(f)):
      E[r["name"]] = r["appE"] == "True"
  return E
E = load_E()
need = sorted(n for n in any_fail if in_aligned(n) and n not in E)
if need:
  open(f"{H}/appE/need_names.csv", "w").write("name\n" + "\n".join(need) + "\n")
  subprocess.run([sys.executable, "-I", f"{H}/appE_check.py", "--names", f"{H}/appE/need_names.csv", "--workers", "4",
                  "--out", f"{H}/appE/appE_extra_{len(need)}.csv"], check=True)
  E = load_E()
feasible_fail = lambda k, n: n in failed[k] and in_aligned(n) and not E[n]  # noqa: E731
vid = [n for n in names if feasible_fail("it319k", n) and in_train(n)]  # aligned benchmark fails we trained on
if "it100k" in failed:
  vid += [n for n in diag if feasible_fail("it100k", n) and in_train(n) and n not in vid][:10]
vid += pick("monkey_jump", lambda n: True, 1) + pick("cartwheel", lambda n: n in d3, 1)
vid = list(dict.fromkeys(vid))
print("video_names", len(vid))

os.makedirs(f"{H}/diag", exist_ok=True)
for fn, L in [("eval_names.txt", ev), ("diag_names.txt", diag), ("video_names.txt", vid)]:
  open(f"{H}/diag/{fn}", "w").write("\n".join(L) + "\n")
