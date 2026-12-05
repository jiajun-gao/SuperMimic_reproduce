# Real-G1 motion list (20 clips)

Test set for a real Unitree G1 with the SuperMimic policy of run lr25gj5b (iteration 319k), 50 Hz control.

- `policy.onnx`: policy only. Input `obs` (1, 1570) float32 = term-major proprio history 10 x 93 + goal 640; output `actions` (1, 29). Motor target = default_joint_pos + action_scale * action (PD).
- `<group>/<NN_clip>/deploy_contract.json`: observation layout, PD gains, action scale, heading alignment and how to build the 10-frame goal window (t + 5k) from the clip's reference.
- `reference.npz` is **not included**: the BONES-SEED license forbids redistributing its motion data. With your own licensed copy (Hugging Face `bones-studio/seed`, G1 retargets, packed with `delta/pack_boneseed.py`), run
  `python deploy/set3/export_quick.py --refs-only --out deploy/motion_list --packed <packed dir>`.

Keep end-to-end latency <= 20 ms (40 ms fell in simulation). The crate clips 10-14 are one sequence; no object mass was simulated.

Training data includes Motion Data by Bones Studio (https://bones.studio/). Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement.

**Simulation stress test (2026-12-04/05):** 128 rollouts per clip and condition on the tested clips. 0 falls under nominal physics, training randomization + sensor noise, +20 ms delay, light and strong pushes (17,280 runs). +40 ms delay: 415/3456 falls, so keep end-to-end latency <= 20 ms. Columns `falls_*` / `ret_*` in `manifest.csv`; `pending` = not tested yet.

| # | folder | what | s | sim return | footprint m | falls <=20 ms | falls 40 ms |
|---|---|---|---|---|---|---|---|
| 1 | 01_walk_jog/01_walk_forward_stop_002__A041_M | Walk forward -> stop | 11.88 | 0.991 | 0.1x2.8 | 0/640 | 5/128 |
| 2 | 01_walk_jog/02_walk_arc_cw_stop_001__A046_M | Walk on a clockwise arc -> stop | 8.7 | 0.9857 | 2.9x1.6 | 0/640 | 4/128 |
| 3 | 01_walk_jog/03_walk_backward_stop_003__A038_M | Walk backward -> stop | 13.46 | 0.9909 | 0.1x2.4 | 0/640 | 0/128 |
| 4 | 01_walk_jog/04_crouch_walk_forward_and_back_turn_360_to_idle_R_002__A492_M | Crouch walk forward and back, turn, stand | 19.08 | 0.9656 | 0.9x3.6 | 0/640 | 95/128 |
| 5 | 01_walk_jog/05_walking_random_direction_R_001__A431 | Random-direction walk | 28.06 | 0.9853 | 4.0x1.1 | 0/640 | 3/128 |
| 6 | 01_walk_jog/06_jog_forward_stop_002__A039 | Jog forward -> stop | 7.36 | 0.9757 | 0.1x3.6 | 0/640 | 12/128 |
| 7 | 02_balance_squat/07_idle_one_foot_left_001__A041_M | Stand on the left leg | 23.16 | 0.9898 | 0.1x0.0 | 0/640 | 5/128 |
| 8 | 02_balance_squat/08_reaching_down_002__A034_M | Reach down to the floor | 7.22 | 0.9941 | 0.1x0.1 | 0/640 | 5/128 |
| 9 | 02_balance_squat/09_squat_001__A362 | Squat x3 | 9.88 | 0.9918 | 0.0x0.2 | 0/640 | 0/128 |
| 10 | 03_crate_sequence/10_lift_crate_start_003__A160_M | Bend down and lift crate | 5.26 | 0.9982 | 0.0x0.1 | 0/640 | 0/128 |
| 11 | 03_crate_sequence/11_lift_crate_walk_ff_start_180_R_002__A160_M | Start walking with crate | 10.12 | 0.994 | 0.2x1.9 | 0/640 | 2/128 |
| 12 | 03_crate_sequence/12_lift_crate_walk_ff_loop_180_R_002__A160_M | Walk with crate (loop) | 9.22 | 0.9925 | 0.2x2.3 | 0/640 | 0/128 |
| 13 | 03_crate_sequence/13_lift_crate_walk_ff_stop_180_R_002__A160_M | Stop walking with crate | 9.42 | 0.9924 | 0.2x1.6 | 0/640 | 0/128 |
| 14 | 03_crate_sequence/14_lift_crate_stop_001__A160_M | Put crate down, stand up | 7.68 | 0.9972 | 0.0x0.1 | 0/640 | 0/128 |
| 15 | 04_spin_dance/15_fancy_spin_R_001__A428 | Fancy slow 360 spin | 4.12 | 0.9843 | 0.2x0.1 | 0/640 | 3/128 |
| 16 | 04_spin_dance/16_dance_basic_turn_v2_360_R_002__A307_M | Ballet turn 360 (feet together) | 7.92 | 0.9779 | 0.2x1.2 | 0/640 | 14/128 |
| 17 | 04_spin_dance/17_dancing_routine_2_003__A026_M | Dance routine in place | 22.36 | 0.9783 | 0.2x0.1 | 0/640 | 6/128 |
| 18 | 04_spin_dance/18_macarena_001__A545 | Macarena (small hops, direction changes) | 27.52 | 0.9605 | 0.3x0.3 | 0/640 | 1/128 |
| 19 | 05_airborne/19_exercise_1_001__A039 | Jumping jacks x3 | 6.06 | 0.9856 | 0.0x0.1 | 0/640 | 0/128 |
| 20 | 05_airborne/20_dance_basic_cross_turn_full_R_001__A310_M | Crossed-leg 360 jump turn | 6.3 | 0.9697 | 0.2x0.1 | 0/640 | 27/128 |
| 21 | 06_showcase/21_dance_basic_cross_turn_full_R_fast_002__A307 | Fast crossed-leg 360 jump turn | 4.84 | 0.9414 | 0.1x0.2 | pending | pending |
| 22 | 06_showcase/22_high_jump_R_003__A379 | High jump in place | 4.26 | 0.9371 | 0.0x0.2 | pending | pending |
| 23 | 06_showcase/23_say_so_003__A467 | Dance with fast spin and hand twists | 9.86 | 0.9352 | 0.3x0.3 | pending | pending |
| 24 | 06_showcase/24_jog_avoid_bump_spin_270_R_001__A243_M | Jog and spin to dodge (needs ~6 m) | 8.4 | 0.9369 | 0.2x5.8 | pending | pending |
| 25 | 06_showcase/25_buckets_R_001__A531 | Basketball jump shot | 8.08 | 0.9333 | 0.3x0.5 | pending | pending |
| 26 | 06_showcase/26_throw_ball_002__A008_M | Ball throws, mimed (29 s) | 29.42 | 0.9862 | 0.3x1.5 | pending | pending |
| 27 | 06_showcase/27_jump_and_land_professional_001__A001 | Professional jump and landing | 12.52 | 0.9825 | 0.0x0.1 | pending | pending |
