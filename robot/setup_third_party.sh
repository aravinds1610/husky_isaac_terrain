#!/usr/bin/env bash
# Set up third_party/ for robot/gen_urdf.sh:
#   third_party/clearpath_common  Clearpath's jazzy description, at the tested commit
#   third_party/ament_prefix      a fake install prefix that links the Clearpath packages, so xacro's
#                                 $(find ...) resolves them without building or installing them
# Usage: robot/setup_third_party.sh [THIRD_PARTY_DIR]   (default: third_party/ in the repo). Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
TP=${1:-third_party}
COMMIT=3ef850050f5b55a4b6672e94fee2fa372be74405
PKGS="clearpath_bt_joy clearpath_common clearpath_control clearpath_customization clearpath_description
clearpath_diagnostics clearpath_generator_common clearpath_generator_mock clearpath_manipulators
clearpath_manipulators_description clearpath_mock_hardware clearpath_mounts_description
clearpath_platform_description clearpath_sensors_description"

mkdir -p "$TP"
if [ ! -d "$TP/clearpath_common/.git" ]; then
  git clone -q -b jazzy https://github.com/clearpathrobotics/clearpath_common.git "$TP/clearpath_common"
fi
git -C "$TP/clearpath_common" -c advice.detachedHead=false checkout -q "$COMMIT"

IDX="$TP/ament_prefix/share/ament_index/resource_index/packages"
mkdir -p "$IDX"
for p in $PKGS; do
  ln -sfn "../../clearpath_common/$p" "$TP/ament_prefix/share/$p"
  : > "$IDX/$p"
done
echo "third_party ready: clearpath_common @ ${COMMIT:0:7}, $(echo $PKGS | wc -w) packages in ament_prefix"
