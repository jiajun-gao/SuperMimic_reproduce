"""Policy inference latency of lr25gj5b (it319k) on the job's GPU, plus CPU references.

Times the deploy graph (_MotionDeployWrapper = exactly what policy.onnx contains: obs 1570 + time_step
-> 29 actions + reference lookups) and the bare actor, at batch 1 (one robot) and batch 4096 (training /
eval), eager and CUDA-graph replay, with and without host<->device copies. Writes <out>/bench.json.
"""
import argparse, json, os, sys, time

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.runners.exporter import _MotionDeployWrapper
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model

p = argparse.ArgumentParser()
p.add_argument("--task", default="SuperMimic-GenCoord-G1")
p.add_argument("--wandb-path", required=True)
p.add_argument("--ckpt-dir", required=True)
p.add_argument("--motion-dir", required=True)
p.add_argument("--onnx", required=True)
p.add_argument("--out-dir", required=True)
p.add_argument("--iters", type=int, default=2000)
p.add_argument("--ort-path", default=os.path.expanduser("~/smo_eval/pylib"))
args = p.parse_args()
configure_torch_backends()
dev = "cuda:0"
os.makedirs(args.out_dir, exist_ok=True)

import wandb  # noqa: E402

runner_cfg = load_runner_cfg(wandb.Api().run(args.wandb_path).config)
env_cfg = load_env_cfg(args.task, play=True)
env_cfg.commands["motion"].motion_file = args.motion_dir
env_cfg.scene.num_envs = 1
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=dev))
base = env.unwrapped
wm = build_world_model(runner_cfg, env, dev)
wm.load_bundle(torch.load(os.path.join(args.ckpt_dir, "world_model.pt"), map_location=dev))
actor = build_actor(runner_cfg, wm, dev)
actor.load_state_dict(torch.load(os.path.join(args.ckpt_dir, "actor.pt"), map_location=dev))
actor.eval()
actor.set_slot_mix({"motion": 1.0})
widths = wm.representation.proprio_term_widths(base.action_manager.total_action_dim)
wrap = _MotionDeployWrapper(actor, base, "motion", widths).eval()
D = wrap.obs_input_size
n_params = sum(p.numel() for p in actor.parameters())
res = {"gpu": torch.cuda.get_device_name(0), "cpu": open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": "),
       "obs_dim": D, "actor_params": n_params, "iters": args.iters, "torch": torch.__version__}
print(res, flush=True)


def stats(t_ms):
  t = np.asarray(t_ms)
  return {"mean_ms": float(t.mean()), "median_ms": float(np.median(t)), "p99_ms": float(np.percentile(t, 99)),
          "max_ms": float(t.max())}


def bench(fn, iters, sync):
  for _ in range(50):
    fn()
  sync()
  t = []
  for _ in range(iters):
    a = time.perf_counter(); fn(); sync(); t.append((time.perf_counter() - a) * 1e3)
  return stats(t)


gsync = torch.cuda.synchronize
nosync = lambda: None


def run_case(tag, model, B, device, copies, graph=False):
  m = model.to(device)
  obs_h = torch.randn(B, D, pin_memory=(device != "cpu"))
  ts_h = torch.full((B, 1), 100.0, pin_memory=(device != "cpu"))
  obs_d, ts_d = obs_h.to(device), ts_h.to(device)
  out_h = torch.empty(B, 29, pin_memory=(device != "cpu"))
  with torch.inference_mode():
    f = (lambda: m(obs_d, ts_d)[0])
    if graph:
      s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
      with torch.cuda.stream(s):
        for _ in range(3):
          f()
      torch.cuda.current_stream().wait_stream(s)
      g = torch.cuda.CUDAGraph()
      with torch.cuda.graph(g):
        static_out = f()
      f = lambda: (g.replay(), static_out)[1]
    if copies:  # realistic single-robot path: obs from host, action back to host
      inner = f
      def f():
        obs_d.copy_(obs_h, non_blocking=True); ts_d.copy_(ts_h, non_blocking=True)
        out_h.copy_(inner(), non_blocking=True)
    r = bench(f, args.iters if B == 1 else max(args.iters // 10, 100), gsync if device != "cpu" else nosync)
  r["batch"] = B
  if B > 1:
    r["per_robot_us"] = r["mean_ms"] * 1e3 / B
  res[tag] = r
  print(f"{tag:38s} {r}", flush=True)


# GPU, one robot
run_case("gpu_b1_eager", wrap, 1, dev, copies=False)
run_case("gpu_b1_eager_with_copies", wrap, 1, dev, copies=True)
run_case("gpu_b1_cudagraph", wrap, 1, dev, copies=False, graph=True)
run_case("gpu_b1_cudagraph_with_copies", wrap, 1, dev, copies=True, graph=True)
# GPU, training / eval batch
run_case("gpu_b4096_eager", wrap, 4096, dev, copies=False)
run_case("gpu_b4096_cudagraph", wrap, 4096, dev, copies=False, graph=True)
# CPU torch on this node, one robot
for th in (1, 4):
  torch.set_num_threads(th)
  run_case(f"cpu_torch_b1_{th}thr", wrap, 1, "cpu", copies=False)
# onnxruntime CPU on this node (the exported file)
sys.path.insert(0, args.ort_path)
import onnxruntime as ort  # noqa: E402

for th in (1, 4):
  o = ort.SessionOptions(); o.intra_op_num_threads = th; o.inter_op_num_threads = 1
  s = ort.InferenceSession(args.onnx, o, providers=["CPUExecutionProvider"])
  feed = {"obs": np.random.randn(1, D).astype(np.float32), "time_step": np.array([[100.0]], np.float32)}
  r = bench(lambda: s.run(None, feed), args.iters, nosync)
  res[f"cpu_onnxruntime_b1_{th}thr"] = r
  print(f"cpu_onnxruntime_b1_{th}thr                {r}", flush=True)

json.dump(res, open(os.path.join(args.out_dir, "bench.json"), "w"), indent=1)
print("[bench] DONE", flush=True)
