"""
Launch the OAK-D LR camera (depthai_ros_driver, depthai v2).

Uses depthai's camera_as_part_of_a_robot.launch.py, which starts the driver
and a depth_image_proc PointCloudXyzrgbNode in one container, but no
robot_state_publisher. depthai's camera.launch.py / rgbd_pcl.launch.py also
start a robot_state_publisher for the camera's own URDF, which would publish
the oak_* frames a second time under `parent_frame`. Here those frames come
from the robot URDF (husky_description, oakd_lr.urdf.xacro, base frame
`oak-d-base_frame` on the sensor arch), and the driver's
publish_tf_from_calibration stays false.

depthai v2 is what the robot's Jetson and the teammate's data pipeline run.
It cannot be installed next to depthai v3 (depthai_ros_driver_v3): both ship
include/depthai/. This file used v3's driver_as_part_of_a_robot.launch.py
until 2026-10.

Topics: /oak/rgb/image_raw, /oak/stereo/image_raw, /oak/points (the
RGB-D cloud; v3 named it /oak/rgbd/points).
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    camera_launch = PathJoinSubstitution([
        FindPackageShare('depthai_ros_driver'),
        'launch',
        'camera_as_part_of_a_robot.launch.py'
    ])

    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=PathJoinSubstitution(
                [FindPackageShare('husky_bringup'), 'config', 'oakd_lr.yaml']),
            description='depthai_ros_driver parameters.'),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(camera_launch),
            launch_arguments={
                'name': 'oak',
                'camera_model': 'OAK-D-LR',
                'params_file': LaunchConfiguration('params_file'),
                'publish_tf_from_calibration': 'false',
            }.items()
        )
    ])
