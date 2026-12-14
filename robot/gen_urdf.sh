#!/usr/bin/env bash
# Regenerate robot/a300.urdf from robot/a300.urdf.xacro (Clearpath jazzy description + sensors).
# package:// mesh URIs are rewritten to absolute paths so Isaac Sim can load them.
set -euo pipefail
cd "$(dirname "$0")/.."
CP=$(realpath third_party/clearpath_common)
DAI=$(ros2 pkg prefix depthai_descriptions)/share/depthai_descriptions
AMENT_PREFIX_PATH=$(realpath third_party/ament_prefix):${AMENT_PREFIX_PATH:-} \
  xacro robot/a300.urdf.xacro is_sim:=true \
  | sed -e "s#package://clearpath_platform_description/#$CP/clearpath_platform_description/#g" \
        -e "s#package://clearpath_mounts_description/#$CP/clearpath_mounts_description/#g" \
        -e "s#package://depthai_descriptions/#$DAI/#g" > robot/a300.urdf
if grep -q "package://" robot/a300.urdf; then echo "unresolved package:// URIs left" >&2; exit 1; fi
echo "wrote robot/a300.urdf"
