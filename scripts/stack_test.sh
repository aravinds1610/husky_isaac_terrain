#!/usr/bin/env bash
# Run a check against the live sim stack, then stop everything this script started.
#
# Usage: scripts/stack_test.sh OUTDIR "LAUNCH_1" ["LAUNCH_2" ...] -- CHECK_COMMAND...
#   LAUNCH_i: arguments for `ros2 launch`, e.g. "husky_isaac_bridge base.launch.py"
#   The check command sees $GT_CSV (true pose log, written by run_sim.py --gt-csv).
#   SIM_ARGS: extra run_sim.py arguments (default: --headless --duration 1800).
# Example: scripts/stack_test.sh /tmp/o "husky_isaac_bridge base.launch.py" -- python3 scripts/ekf_check.py --gt-csv '$GT_CSV'
# ros2 launch is started with SIGINT restored (see below), so SIGINT stops it and its nodes cleanly.
set -u
OUT=${1:?OUTDIR}; shift
LAUNCHES=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do LAUNCHES+=("$1"); shift; done
shift  # --
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"
set +u
source /opt/ros/jazzy/setup.bash
source "$HERE/ros_ws/install/setup.bash"
set -u
export GT_CSV="$OUT/gt.csv"
rm -f "$GT_CSV"
stale=$(pgrep -f "run_sim.py|ros2 launch|fastlio_mapping|isaac_to_livox|base_controller|ekf_node|controller_server|slam_toolbox" | grep -v $$)
if [ -n "$stale" ]; then echo "stack_test: processes already running, refusing: $stale" >&2; exit 2; fi

"$HOME/isaacsim/python.sh" "$HERE/scripts/run_sim.py" ${SIM_ARGS:---headless --duration 1800} --gt-csv "$GT_CSV" \
    > "$OUT/sim.log" 2>&1 &
SIM=$!
for _ in $(seq 120); do [ -s "$GT_CSV" ] && break; sleep 1; done
PIDS=()
i=0
for l in "${LAUNCHES[@]}"; do
    # background jobs start with SIGINT ignored and their children inherit that, so the nodes would ignore
    # ros2 launch's SIGINT on shutdown: restore the default handler before exec
    python3 -c 'import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execvp(sys.argv[1], sys.argv[1:])' \
        ros2 launch $l > "$OUT/launch_$i.log" 2>&1 &
    PIDS+=($!); i=$((i + 1))
done
(cd "$HERE" && eval "$@") 2>&1 | tee "$OUT/check.log"
CODE=${PIPESTATUS[0]}

for p in "${PIDS[@]}"; do kill -INT "$p" 2>/dev/null; done
for p in "${PIDS[@]}"; do for _ in $(seq 30); do kill -0 "$p" 2>/dev/null || break; sleep 1; done; done
pkill -TERM -P "$SIM" 2>/dev/null; kill -TERM "$SIM" 2>/dev/null
for _ in $(seq 30); do kill -0 "$SIM" 2>/dev/null || break; sleep 1; done
left=$(pgrep -f "run_sim.py|fastlio_mapping|isaac_to_livox|base_controller|ekf_node|robot_state_publisher|twist_mux|lio_base_odom|controller_server|planner_server|bt_navigator|slam_toolbox|fusion_node|aisens|pointcloud_to_laserscan|explore|rviz2|depth_to_points|ground_relative" | grep -v $$)
if [ -n "$left" ]; then
    echo "stack_test: still running after stop, killing: $(ps -o pid=,comm= -p $(echo $left | tr ' ' ','))" >&2
    kill -TERM $left 2>/dev/null; sleep 3; kill -KILL $left 2>/dev/null
fi
echo "stack_test: check exit $CODE"
exit "$CODE"
