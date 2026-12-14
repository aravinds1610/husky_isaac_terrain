#!/usr/bin/env bash
# FAST-LIO against Isaac ground truth: sim (scripted drive) + isaac_to_livox + fastlio_mapping + lio_check.
#
# Usage: scripts/lio_drive_test.sh OUTDIR [RECORD_SECONDS] [run_sim.py args...]
#   e.g. scripts/lio_drive_test.sh /tmp/out 240 --drive --drive-dist 40
# FUSION=1 also runs model D (aisens_inference fusion_node, .venv python) with scripts/fusion_check.py,
# and a GPU memory watchdog that stops the fusion node above VRAM_LIMIT_MIB (default 7680 of 8188).
# Nodes are started from their install paths, not `ros2 run`: killing `ros2 run` leaves the node
# running (2026-12-14: stale FAST-LIO instances doubled /Odometry). The script stops every node it
# started and fails if any is left.
set -u
OUT=${1:?OUTDIR}; REC_S=${2:-240}; shift 2 || shift $#
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"
set +u  # the ROS setup scripts read unset variables
source /opt/ros/jazzy/setup.bash
source "$HERE/ros_ws/install/setup.bash"
set -u
INST=$HERE/ros_ws/install
LIO_CFG=${LIO_CFG:-$HERE/ros_ws/src/husky_bringup/config/fastlio_mid360_real.yaml}

stale=$(pgrep -x "fastlio_mapping|isaac_to_livox")
if [ -n "$stale" ]; then echo "[test] FAIL: already running, stop these first: $stale"; exit 1; fi

PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT

FUSION=${FUSION:-0}; VRAM_LIMIT_MIB=${VRAM_LIMIT_MIB:-7680}
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }
echo "[test] GPU memory before start: $(vram) MiB"
~/isaacsim/python.sh "$HERE/scripts/run_sim.py" --headless --duration $((REC_S + 60)) \
    --gt-csv "$OUT/gt.csv" "$@" > "$OUT/sim.log" 2>&1 &
SIM=$!
for _ in $(seq 1 90); do ros2 topic list 2>/dev/null | grep -q /livox/points_raw && break; sleep 2; done
echo "[test] sim publishing"
python3 "$HERE/scripts/lio_check.py" --seconds "$REC_S" --gt-csv "$OUT/gt.csv" > "$OUT/check.txt" 2>&1 &
REC=$!
sleep 2
"$INST/husky_isaac_bridge/lib/husky_isaac_bridge/isaac_to_livox" --ros-args -p use_sim_time:=true \
    > "$OUT/conv.log" 2>&1 &
PIDS+=($!)
"$INST/fast_lio/lib/fast_lio/fastlio_mapping" --ros-args --params-file "$LIO_CFG" -p use_sim_time:=true \
    > "$OUT/lio.log" 2>&1 &
PIDS+=($!)
if [ "$FUSION" = 1 ]; then
    echo "[test] GPU memory with sim + FAST-LIO: $(vram) MiB"
    python3 "$HERE/scripts/fusion_check.py" --seconds "$REC_S" --out "$OUT" > "$OUT/fusion_check.txt" 2>&1 &
    "$HERE/.venv/bin/python" -m aisens_inference.fusion_node --ros-args \
        --params-file "$INST/husky_isaac_bridge/share/husky_isaac_bridge/config/fusion_isaac.yaml" \
        -p model_dir:="$HERE/model_d" -p core_path:="$INST/aisens_inference/share/aisens_inference/core" \
        -p use_sim_time:=true > "$OUT/fusion.log" 2>&1 &
    FUS=$!
    PIDS+=($FUS)
    (   # watchdog: one line per second; stops the fusion node (only) above the limit
        while kill -0 $FUS 2>/dev/null; do
            m=$(vram); echo "$(date +%s) $m" >> "$OUT/vram.log"
            if [ "$m" -gt "$VRAM_LIMIT_MIB" ]; then
                echo "[watchdog] $m MiB > $VRAM_LIMIT_MIB: stopping fusion_node" | tee -a "$OUT/vram.log"
                kill $FUS; break
            fi
            sleep 1
        done ) &
    sleep 60; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "$OUT/gpu_apps.csv"
fi
wait $REC
cleanup
wait "$SIM" 2>/dev/null
sleep 3
left=$(pgrep -x "fastlio_mapping|isaac_to_livox")
cat "$OUT/check.txt"
if [ "$FUSION" = 1 ]; then
    cat "$OUT/fusion_check.txt"
    grep -E "Model D loaded|device|points .* ms" "$OUT/fusion.log" | head -3
    grep -E "points .* ms" "$OUT/fusion.log" | tail -2
    echo "[test] GPU memory peak during the run: $(sort -k2 -n "$OUT/vram.log" | tail -1 | cut -d' ' -f2) MiB (limit $VRAM_LIMIT_MIB)"
    grep watchdog "$OUT/vram.log"
    echo "[test] per process 60 s after fusion start:"; cat "$OUT/gpu_apps.csv"
    kill -0 $FUS 2>/dev/null && left="$left fusion_node($FUS)"
fi
grep "^\[drive\]" "$OUT/sim.log"
if [ -n "$left" ]; then echo "[test] FAIL: processes left: $left"; exit 1; fi
echo "[test] all processes stopped"
