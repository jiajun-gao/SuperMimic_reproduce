# Checkpoint: SuperMimic run lr25gj5b, iteration 319k (final)

The policy used for the real Unitree G1 tests. `deploy/motion_list/policy.onnx` is the same actor exported to ONNX.

| File | Content |
|---|---|
| `actor.pt` | actor state dict: proprio-history encoder, motion-goal encoder, decoder, observation/goal normalizers |
| `world_model.pt` | `{"dynamics": …, "sim_context": …}`: learned dynamics MLP + state normalization |
| `critic.pt` | critic state dict |
| `run_config.json` | runner config of the run (for `--run-config`) |
| `SHA256SUMS` | checksums |

The files hold network weights and normalization statistics only (no motion data).

## Training

- Code: `upstream/supermimic` @ deaf759 + `patches/supermimic_deaf759_lr-schedule.patch`, `upstream/mjlab_research` @ 6ea3e57
  (MuJoCo / MuJoCo-Warp 4.0.1, G1 with ankle tendons).
- Data: BONES-SEED G1 retargets at 50 Hz, name-filtered to 129,188 clips (263 h);
  list in `results/bones_seed_filtered_manifest.json`.
- Command (1× H200, 9 h 46 min, 320k iterations, 4096 envs, other settings at the code defaults):

  ```bash
  python upstream/supermimic/src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 --motion-file <packed dir> \
    --runner.max-iterations 320000 --runner.actor-obs proprio --runner.history-length 10 \
    --runner.lr-schedule cosine --runner.lr-decay-iterations 250000 --runner.lr-final-ratio 0.03
  ```

## Results (paper evaluation protocol)

- Our App. E-aligned BONES-SEED set (129,454 clips): 21 falls. Training set (129,188): 72 falls, normalized return 0.963.
- Real-robot readiness in simulation (ONNX closed loop): 0 falls under training randomization, sensor noise, pushes and
  +20 ms latency on the tested clips; +40 ms latency causes falls.

## Use (no W&B account needed)

`run_config.json` is the runner config of this run exported from W&B (identical to what the scripts loaded from W&B;
no paths or account data). Pass it with `--run-config`:

```bash
# evaluation with the paper protocol (needs your own licensed BONES-SEED data, packed)
python delta/eval_tracking.py --run-config checkpoints/lr25gj5b_it319k/run_config.json \
  --ckpt-dir checkpoints/lr25gj5b_it319k --motion-file <packed dir or npz glob> --out results.json

# deployment check: ONNX export + closed loop, or stress tests
python deploy/deploy_check.py --mode onnx --run-config checkpoints/lr25gj5b_it319k/run_config.json \
  --ckpt-dir checkpoints/lr25gj5b_it319k --motion-dir <small packed dir> --out-dir out/
```

Configs of the other two runs (`p97n5bvh`, `d3chonww`) are in `results/run_configs/` for reference; their
checkpoints are not published.

## License and attribution

Training data includes Motion Data by Bones Studio (https://bones.studio/). Use of the underlying dataset is subject to
the BONES Motion Capture Dataset License Agreement (https://bones.studio/info/seed-license).
