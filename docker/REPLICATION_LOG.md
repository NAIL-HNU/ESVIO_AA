---
venue: ICRA
year: 2024
repo: NAIL-HNU__ESVIO_AA
url: https://github.com/NAIL-HNU/ESVIO_AA
commit: 5f7149b
paper: IMU-Aided Event-based Stereo Visual Odometry
languages: C++
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, docker/entrypoint.sh, docker/run_demo.sh, docker/system_dsec_headless.launch, docker/eval_traj.py
base_image: ros:noetic-ros-base-focal
gpu_required: "no"
data: downloaded authors' repacked DSEC zurich_city_04_a_imu.bag (8.3 GB, public Google Drive); ground truth bundled
demo: headless ESVIO_AA (AA-map mapping + IMU-aided TS tracking) on DSEC zurich_city_04_a, trajectory evaluated (ATE/RPE) against the bundled GT
run_command: docker build -t osrr/nail-hnu__esvio_aa:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro -v <out>:/out -e OUT_DIR=/out osrr/nail-hnu__esvio_aa:demo
result: partial
result_detail: "DSEC city04_a (35 s, 238 m) tracked end to end at 0.05x on 3 CPUs, 3493 poses; ATE 4.24 / 4.59 m, RPE t 10.2 / 10.7 % in 2 runs vs paper Table IV/III 1.05 m / 3.46 % (worse than paper's ESVO 3.71 m); authors' bundled trajectory re-evaluated: ATE 1.051 m (matches Table IV exactly); at 0.2x (upstream rate) and 0.1x tracking is lost and esvo_Tracking crashes"
fixes: snapshots.ros.org apt 403 -> packages.ros.org with current ros.key; headless launch (no rqt/rviz) with bag/rate/output args and required rosbag play; PATH_TO_SAVE_TRAJECTORY overridden (hard-coded /home/njk); play rate 0.05 instead of 0.2 (CPU budget); own ATE/RPE evaluator (rpg_trajectory_evaluation not bundled) with fitted GT-camera body rotation for RPE
image_size: 4.03 GB
build_minutes: 3
work_minutes: 75
date: "2026-12-19"
---

## Summary

ESVIO_AA builds cleanly in a ROS Noetic container (dependencies from the repo's
`dependencies.yaml`, only the apt source of the base image had to be fixed) and the full
system (two time-surface nodes, two AA-map nodes, TOS node, `esvo2_Mapping`, `esvo_Tracking`
with IMU prior) runs headless on the authors' own repacked DSEC bag `zurich_city_04_a_imu.bag`,
tracking the whole 35 s / 238 m sequence. The accuracy of the paper is not reproduced on this
CPU-limited host: ATE RMSE 4.24 m and 4.59 m (two runs) vs 1.05 m in Table IV, RPE translation
10.2-10.7 % vs 3.46 % (Table III); the estimated path is ~9 % short (217.6 m vs 238.4 m). The
evaluator itself is validated: on the authors' bundled trajectories it reproduces Table IV
exactly for all six DSEC sequences (e.g. city04_a 1.051 m ours / 3.711 m ESVO). The run had to
use 0.05x playback (upstream: 0.2x) because at 0.2x and 0.1x tracking is lost and
`esvo_Tracking` exits / crashes; the gap may therefore be due to the real-time coupling of the
nodes on 3 CPUs, but this could not be confirmed. Result: `partial`.

## Repository

- `esvio_image_representation/` -- TS / AA-map / linear-TS node (`representation_mode`).
- `esvo_core/` -- `esvo2_Mapping` (block matching on AA maps, depth fusion) and `esvo_Tracking`
  (TS-to-map registration with IMU prior on `/imu/data`); DSEC launch
  `launch/system/DSEC/system_dsec.launch` (hard-coded bag `/home/njk/data/dsec/...`, rqt + rviz),
  configs `cfg/mapping/mapping_dsec_AA.yaml`, `cfg/tracking/tracking_dsec.yaml`
  (`PATH_TO_SAVE_TRAJECTORY: /home/njk/output/esvo/`).
- `trajectory/{04a..04e,11a}/` -- authors' ESVIO_AA (`_ours`) and ESVO (`_ori`) trajectories plus
  ground truth (`stamped_groundtruth_alignment.txt`, LiDAR GT rotated to the camera system, 5 Hz).
- `esvo_time_surface/`, `events_repacking_helper/`, `stereo_rig_design/` (unused here).
- No Dockerfile, no tests, no evaluation script.

## Steps

1. Read README, launch files and configs. Data: README links two repacked bags on Google Drive.
   `zurich_city_04_a_imu.bag` (8,268,066,746 B) downloads without login via
   `drive.usercontent.google.com/download?id=14X_iXLNn25mYKAtqgo3qSTQDtxnmyazs&export=download&confirm=t`;
   the 04b link returns 404. Bag: 35.0 s, `/davis/{left,right}/events` (dvs_msgs/EventArray),
   `/imu/data`; ~20 min download.
2. Paper numbers (arXiv 2405.04071): Table IV ATE RMSE city04_a ESVO 371.1 cm, ours 105.0 cm;
   Table III RPE city04_a ours R 0.08 deg/m, t 3.46 % (Table V w/ IMU: 3.84 %). Protocol only
   "evaluation tool of Zhang & Scaramuzza".
3. Wrote `docker/eval_traj.py` (numpy only): ATE with SE(3) Umeyama alignment (no scale), nearest
   association within 20 ms. On the bundled files it gives 04a 1.051 / 3.711 m, 04b 0.667, 04c
   6.379 / 13.571, 04d 6.998 / 26.766, 04e 1.303 / 7.949, 11a 0.927 / 3.639 m -- identical to
   Table IV for all "ours" values and 5 of 6 ESVO values (04b ESVO 0.914 vs 1.166 m). A naive RPE
   gave ~90 % because the GT orientation is not the camera frame (GT body moves along -x); after
   fitting a constant rotation between GT body and camera frame the RPE (10-50 % sub-trajectories)
   is 3.16 % on city04_a ours (paper 3.46 %), 6.44 % on 04c (paper 6.47 %).
4. Dockerfile on `ros:noetic-ros-base-focal`. First build:
   `E: Failed to fetch http://snapshots.ros.org/noetic/final/ubuntu/dists/focal/main/binary-amd64/Packages 403 Forbidden`;
   fixed by replacing the source with packages.ros.org and the current ros.key. Dependencies via
   `vcs import < dependencies.yaml` (catkin_simple 0e62848, eigen_catkin 3323b38, eigen_checks
   22a6247, gflags_catkin fc38fc5, glog_catkin 40a9eda, minkindr 564f126, minkindr_ros 5528b04,
   rpg_dvs_ros b7fce27); `catkin build esvo_core esvio_image_representation` with `-j3 -p 3`,
   `MAKEFLAGS=-j3`: 10 packages, 59 s, no source changes. Non-root `USER esvio`. Image 4.03 GB.
5. `docker/system_dsec_headless.launch`: copy of the DSEC launch without rqt_gui/rviz, bag / rate /
   out_dir args, `rosbag play` `required="true"` so the launch ends with the bag,
   `PATH_TO_SAVE_TRAJECTORY` overridden. Note: the trajectory file is written inside
   `publishPath()`, so `VISUALIZE_TRAJECTORY` must stay true.
6. Run 1 had `roslaunch --wait` (waits for an external master, hung) -> removed.
   Run at the upstream rate 0.2x: after 5 s `esvo_Tracking.cpp:229] Logic error ! There must be a
   pose for the given timestamp, because mapping has been finished.` -> exit 255 (mapping
   published a map with a stamp earlier than the first tracking pose; mapping lags on 3 CPUs).
7. Run at 0.05x (the rate of the original ESVO 04a launch in `esvo_time_surface`): whole bag
   processed in ~12 min, 3493 poses, mapping 698 cycles (20 Hz sim time, mean 59 ms per cycle),
   ATE 4.237 m, RPE t 10.18 %, R 0.143 deg/m. Per-GT-pose error (every 10th) 5.6 4.7 3.8 2.3 0.8
   2.4 4.3 5.7 6.4 5.7 4.1 2.4 1.8 1.6 2.2 3.8 5.6 7.6 m (bundled ours: 2.2 ... 2.0, max 2.2 m);
   estimated path 217.6 m vs GT 238.4 m (bundled: 230.9 / 232.9 m). The first 6 s matched the
   bundled trajectory to within ~2 m.
8. Repeat at 0.05x (run in parallel with a 0.1x run): ATE 4.588 m, RPE t 10.69 %, R 0.146 deg/m.
   0.1x run: tracking lost at ~6 s, mapping `RESET THE SYSTEM`, then `double free or corruption
   (!prev)` in esvo_Tracking (exit -6); 574 poses.
9. Default `PLAY_RATE` set to 0.05. PASS criterion (ATE <= 2.0 m, about twice the paper value and
   below ESVO 3.71 m) was fixed before the runs and left unchanged; the demo prints FAIL.

All containers: `--cpus=3`, `-e NVIDIA_VISIBLE_DEVICES=void`, `-e ROS_DOMAIN_ID=14` (ROS 1:
isolation comes from the per-container network namespace); builds with 3 jobs.

## Result

```
[demo] authors' published trajectory (trajectory/04a), evaluated with docker/eval_traj.py:
[eval] associated 167/174 GT poses (3327 estimates), GT length 232.9 m
[eval] ATE RMSE (SE3-aligned) = 1.051 m; RPE t = 3.16 %, RPE R = 0.073 deg/m
[demo] running ESVIO_AA on /data/zurich_city_04_a_imu.bag at rate 0.05, output in /out
...
[demo] estimated poses: 3493
[demo] this run, evaluated against ground truth:
[eval] associated 173/174 GT poses (3493 estimates), GT length 238.4 m
[eval] ATE RMSE (SE3-aligned) = 4.237 m; RPE t = 10.18 %, RPE R = 0.143 deg/m
[demo] RESULT: FAIL (ATE 4.237 m > 2.0 m; paper Table IV: 1.050 m, ESVO 3.711 m)
```

| city04_a | ATE [m] | RPE t [%] | RPE R [deg/m] |
|---|---|---|---|
| paper ESVIO_AA (Table IV/III) | 1.050 | 3.46 | 0.08 |
| paper ESVO | 3.711 | 8.12 | 0.10 |
| bundled `_ours`, our evaluator | 1.051 | 3.16 | 0.073 |
| this replication, run 2 (0.05x) | 4.237 | 10.18 | 0.143 |
| this replication, run 4 (0.05x) | 4.588 | 10.69 | 0.146 |

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/NAIL-HNU__ESVIO_AA.git
cd NAIL-HNU__ESVIO_AA
mkdir -p <data> <out> && chmod a+w <out>
curl -L -o <data>/zurich_city_04_a_imu.bag \
  "https://drive.usercontent.google.com/download?id=14X_iXLNn25mYKAtqgo3qSTQDtxnmyazs&export=download&confirm=t"
docker build --progress=plain -t osrr/nail-hnu__esvio_aa:demo .
docker run --rm --name osrr_esvio_aa --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void \
  -v <data>:/data:ro -v <out>:/out -e OUT_DIR=/out osrr/nail-hnu__esvio_aa:demo
# faster machine / upstream rate: add -e PLAY_RATE=0.2 (and drop --cpus)
# evaluate any trajectory: docker run --rm -v <out>:/out osrr/nail-hnu__esvio_aa:demo \
#   python3 -I /esvio_docker/eval_traj.py /catkin_ws/src/ESVIO_AA/trajectory/04a/stamped_groundtruth_alignment.txt /out/stamped_traj_estimate_ours.txt
```

## Limitations / notes

- Accuracy gap (4.2-4.6 m vs 1.05 m ATE) is consistent over two runs; its cause is not
  identified. The system is a set of asynchronous ROS nodes coupled by sim time (20 Hz `/sync`
  timer, 100 Hz tracking loop). Do the results depend on CPU speed? Not confirmed: the authors
  ran at 0.2x on a desktop, here 3 CPUs forced 0.05x, and 0.2x/0.1x failed (tracking lost). The
  host GPU was not used (none needed; the code is CPU only). Not tried: more CPUs, other rates (e.g. 0.02x).
- Only city04_a is publicly available as the authors' repacked bag (04b link is 404; others
  "please contact us"). The original DSEC h5 + IMU would need repacking with
  `events_repacking_helper` (not attempted).
- Our RPE is an approximation of rpg_trajectory_evaluation (segment lengths 10-50 % of the path,
  constant GT/camera rotation fitted); ATE matches the paper's Table IV exactly.
- Upstream issues seen: tracking `exit(-1)` on a map older than the first pose; `double free or
  corruption` in esvo_Tracking after a mapping reset; hard-coded `/home/njk` paths in launch/cfg.
- Wall time per run ~12 min at 0.05x; bag 8.3 GB.

## Reviewer note (2026-12-19)
Verified in the run logs. Our evaluator on the authors' bundled city04_a trajectory gives ATE 1.051 m, matching Table IV, which validates the evaluator. Our own runs give ATE 4.237 / 4.588 m and RPE t 10.18 / 10.69 %. The demo prints `[demo] RESULT: FAIL` under the threshold fixed before the runs (ATE ≤ 2.0 m); it was not relaxed. Partial: the paper's method ran end to end on the authors' own data, but accuracy is about 4x worse than Table IV (worse than the ESVO baseline). It needed 0.05x playback on 3 CPUs because of the tracker crashes at 0.2x/0.1x. The cause of the gap (CPU-speed coupling?) is unconfirmed.
