#!/usr/bin/env bash
# Watch Nav2 drive the A300 through the obstacle field: Isaac Sim window + RViz, the full sim stack, and
# nav_check.py sending the goals (goal 1 ~20 m in, then the far corner in 25 m legs) and judging them on the
# true pose. Close nothing by hand: the script stops everything when the run ends (or press Ctrl+C here).
#
# Usage: scripts/watch_nav.sh [OUTDIR]        (default /tmp/husky_watch; results in OUTDIR/check.log, nav_path.png)
# GPU: the Isaac window costs ~1-2 GB more than headless (headless peak 5.7 of 8 GB). If memory runs short,
# run with MODEL=model:=false (drops model D, ~0.5 GB; also the sim runs faster without it).
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-/tmp/husky_watch}
PARAMS=$HERE/ros_ws/install/husky_isaac_bridge/share/husky_isaac_bridge/config/navigation_params_sim.yaml
SIM_ARGS="--duration 9000" exec "$HERE/scripts/stack_test.sh" "$OUT" \
    "husky_isaac_bridge base.launch.py static_map:=true" \
    "husky_isaac_bridge perception.launch.py ${MODEL:-}" \
    "husky_isaac_bridge view.launch.py" \
    "husky_navigation autonomy.launch.py use_sim_time:=true slam:=false scan_cloud:=/cloud_ground_relative params_file:=$PARAMS" \
    -- python3 scripts/nav_check.py --gt-csv '$GT_CSV' --out "$OUT"
