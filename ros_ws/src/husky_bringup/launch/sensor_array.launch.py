"""
Launch file for the complete Husky sensor array.

Brings up the drivers for the sensors on the Husky's sensor arch:

- Livox MID-360 LiDAR   (enable_lidar)
- OAK-D LR camera       (enable_camera)
- Premium radar         (enable_radar)
- FAST-LIO SLAM         (enable_fast_lio)

Each sensor has its own enable flag so a single unpowered or uninstalled
device does not take the whole bringup down with it.

TF layout
---------
This file publishes NO sensor TFs. The sensor frames are links in the robot
URDF (husky_description, sensor_arch:=true), published by the base bringup's
robot_state_publisher:

    base_link -> top_plate_link -> sensor_arch_mount_link -> sensor_arch_forward_link
        -> livox_frame -> livox_imu_link
        -> oak-d-base_frame -> oak_* camera frames
        -> left_radar_link, right_radar_link

The layout is the teammate's sensor model (sensor_sim_config, commit 7874d4e).
Until 2026-10 this file published base_link -> sensor_array -> sensor statics
with unmeasured offsets; those were dropped when the model was integrated,
because two publishers for one frame break the tree. Mount poses are now
xacro args of husky_description (HUSKY_* env overrides).

FAST-LIO still publishes `camera_init -> body` as its own odometry branch; `body`
is deliberately NOT stitched under base_link (a second parent would make the tree
ill-formed). fast_lio.launch.py's lio_base_odom pins `camera_init` under `odom`
and republishes /Odometry at base_link for the EKF.
"""

import os

from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

# Sensor -> (label, enable arg, our launch file, driver pkg, artefact that proves
# the driver is really usable). The artefact matters: the workspace default
# `livox_ros_driver2` is a msgs-only stub that FAST-LIO builds against, so the
# package resolves fine while `livox_ros_driver2_node` does not exist. Checking
# only the package name would wave that straight through into a launch abort.
#   ('exec', name)  -> lib/<pkg>/<name> must exist
#   ('share', path) -> share/<pkg>/<path> must exist
SENSORS = (
    ('Livox MID-360', 'enable_lidar', 'livox_mid360.launch.py',
     'livox_ros_driver2', ('exec', 'livox_ros_driver2_node')),
    ('OAK-D LR', 'enable_camera', 'oakd_camera.launch.py',
     'depthai_ros_driver', ('share', 'launch/camera_as_part_of_a_robot.launch.py')),
    ('premium radar', 'enable_radar', 'premium_radar.launch.py',
     'off_highway_premium_radar', ('exec', 'driver')),
    ('FAST-LIO', 'enable_fast_lio', 'fast_lio.launch.py',
     'fast_lio', ('exec', 'fastlio_mapping')),
)


def _listing(directory, suffix=''):
    """Return a short 'found instead: a, b, c' hint, or '' when there is nothing to say."""
    try:
        names = sorted(n for n in os.listdir(directory) if n.endswith(suffix))
    except OSError:
        return ''
    if not names:
        return ''
    shown = ', '.join(names[:8]) + (', ...' if len(names) > 8 else '')
    return f' Found instead: {shown}.'


def _missing_artefact(driver_pkg, requirement):
    """
    Return a human-readable reason the driver is unusable, or None if it is fine.

    The expected artefact names are inherited from the pre-existing launch files
    and are NOT verified against the drivers themselves -- all three arrive from
    a separate branch. So when a package is present but the expected name is
    not, say what IS there. Otherwise a renamed executable looks identical to a
    missing driver, and the sensor gets skipped for a reason nobody can see.
    """
    try:
        share = get_package_share_directory(driver_pkg)
    except PackageNotFoundError:
        return f"package '{driver_pkg}' is not installed."

    kind, rel = requirement
    if kind == 'share':
        if not os.path.exists(os.path.join(share, rel)):
            return (f"'{driver_pkg}' is installed but has no {rel}."
                    + _listing(os.path.join(share, os.path.dirname(rel)), '.py'))
        return None

    # 'exec': share is <prefix>/share/<pkg>, so climb to <prefix>/lib/<pkg>.
    libexec = os.path.join(os.path.dirname(os.path.dirname(share)), 'lib', driver_pkg)
    if not os.path.exists(os.path.join(libexec, rel)):
        return (f"'{driver_pkg}' is installed but provides no '{rel}' executable."
                + _listing(libexec))
    return None


def include_available_sensors(context, *args, **kwargs):
    """
    Include each enabled sensor, skipping any whose driver is not installed.

    A plain IncludeLaunchDescription raises PackageNotFoundError the moment a
    driver package is missing, and that kills the entire bringup -- LiDAR and
    FAST-LIO included. On a robot, one uninstalled or unpowered accessory
    should cost you that accessory, not the whole stack.
    """
    actions = []
    for label, flag, launch_file, driver_pkg, requirement in SENSORS:
        # Match IfCondition's accepted spellings rather than just literal 'true'.
        if context.launch_configurations.get(flag, 'true').lower() not in ('true', '1'):
            continue
        reason = _missing_artefact(driver_pkg, requirement)
        if reason is not None:
            actions.append(LogInfo(
                msg=f'[sensor_array] SKIPPING {label}: {reason} Install it, or '
                    f'pass {flag}:=false to silence this.'))
            continue
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([FindPackageShare('husky_bringup'),
                                      'launch', launch_file]))))
    return actions


def generate_launch_description():
    args = [
        DeclareLaunchArgument('enable_lidar', default_value='true',
                              description='Launch the Livox MID-360 driver.'),
        DeclareLaunchArgument('enable_camera', default_value='true',
                              description='Launch the OAK-D LR driver '
                                          '(needs depthai_ros_driver, depthai v2).'),
        DeclareLaunchArgument('enable_radar', default_value='true',
                              description='Launch the premium radar driver '
                                          '(needs off_highway_premium_radar).'),
        DeclareLaunchArgument('enable_fast_lio', default_value='true',
                              description='Launch FAST-LIO LiDAR-inertial odometry.'),
    ]

    return LaunchDescription(args + [
        OpaqueFunction(function=include_available_sensors),
    ])
