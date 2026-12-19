#!/bin/bash
# Headless ESVIO_AA run on the repacked DSEC zurich_city_04_a bag, then ATE/RPE evaluation
# against the ground truth bundled in trajectory/04a. Prints "[demo] RESULT: PASS|FAIL".
set -u
BAG=${BAG:-/data/zurich_city_04_a_imu.bag}
PLAY_RATE=${PLAY_RATE:-0.05}
OUT_DIR=${OUT_DIR:-$(mktemp -d)}
ATE_PASS_M=${ATE_PASS_M:-2.0}
GT=/catkin_ws/src/ESVIO_AA/trajectory/04a/stamped_groundtruth_alignment.txt
REF=/catkin_ws/src/ESVIO_AA/trajectory/04a/stamped_traj_estimate_ours.txt
EST="$OUT_DIR/stamped_traj_estimate_ours.txt"
export ROSCONSOLE_STDOUT_LINE_BUFFERED=1

if [ ! -f "$BAG" ]; then
  echo "[demo] bag not found: $BAG (download zurich_city_04_a_imu.bag, see README.md 4.2)"
  echo "[demo] RESULT: FAIL"
  exit 1
fi
mkdir -p "$OUT_DIR"
rm -f "$EST"

echo "[demo] authors' published trajectory (trajectory/04a), evaluated with docker/eval_traj.py:"
python3 -I /esvio_docker/eval_traj.py "$GT" "$REF"

echo "[demo] running ESVIO_AA on $BAG at rate $PLAY_RATE, output in $OUT_DIR"
start=$(date +%s)
roslaunch /esvio_docker/system_dsec_headless.launch bag:="$BAG" rate:="$PLAY_RATE" \
    out_dir:="$OUT_DIR" > "$OUT_DIR/roslaunch.log" 2>&1
echo "[demo] roslaunch finished after $(( $(date +%s) - start )) s; log tail:"
grep -v "^\s*$" "$OUT_DIR/roslaunch.log" | tail -n 15

if [ ! -s "$EST" ]; then
  echo "[demo] no trajectory written"
  echo "[demo] RESULT: FAIL"
  exit 1
fi
echo "[demo] estimated poses: $(wc -l < "$EST")"
echo "[demo] this run, evaluated against ground truth:"
out=$(python3 -I /esvio_docker/eval_traj.py "$GT" "$EST")
echo "$out"
ate=$(echo "$out" | sed -n 's/.*ATE RMSE (SE3-aligned) = \([0-9.]*\) m.*/\1/p')
if [ -n "$ate" ] && python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)" "$ate" "$ATE_PASS_M"; then
  echo "[demo] RESULT: PASS (ATE ${ate} m <= ${ATE_PASS_M} m; paper Table IV: 1.050 m, ESVO 3.711 m)"
else
  echo "[demo] RESULT: FAIL (ATE ${ate:-n/a} m > ${ATE_PASS_M} m; paper Table IV: 1.050 m, ESVO 3.711 m)"
  exit 1
fi
