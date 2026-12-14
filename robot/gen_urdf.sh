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
# Clearpath's a300 macro puts base_footprint at +wheel_radius ABOVE chassis_link (0.30 m above the ground here),
# though its comment says "on the ground below the robot". The nav stack (pointcloud_to_laserscan's height slice,
# husky_description) needs it on the ground: move it to (front wheel centre z - wheel radius) in chassis_link.
python3 - <<'PY'
import re
import xml.etree.ElementTree as ET
path = "robot/a300.urdf"
root = ET.parse(path).getroot()
J = {j.find("child").get("link"): (j.find("parent").get("link"), j.find("origin")) for j in root.findall("joint")}
z, link = 0.0, "front_left_wheel_link"
while link != "chassis_link":
    parent, o = J[link]
    z += float(((o.get("xyz") if o is not None else None) or "0 0 0").split()[2])
    link = parent
radius = float(next(l for l in root.findall("link") if l.get("name") == "front_left_wheel_link")
               .find("collision/geometry/cylinder").get("radius"))
ground = round(z - radius, 4)
text = open(path).read()
text, n = re.subn(r'(<joint name="base_footprint_joint" type="fixed">\s*<origin rpy="0 0 0" xyz=")0 0 [-0-9.]+(")',
                  rf"\g<1>0 0 {ground}\g<2>", text)
assert n == 1, "base_footprint_joint not found"
open(path, "w").write(text)
print(f"base_footprint moved to z {ground} in chassis_link (ground under the wheels)")
PY
echo "wrote robot/a300.urdf"
