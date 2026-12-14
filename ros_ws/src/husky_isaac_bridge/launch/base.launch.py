"""Sim robot base: everything the real Husky runs below Nav2, on top of Isaac Sim (run_sim.py).

- robot_state_publisher  robot/a300.urdf (+ /joint_states from Isaac -> wheel TFs)
- base_controller        cmd_vel -> wheels, wheel odometry (stands in for husky_velocity_controller)
- twist_mux              config/twist_mux.yaml (real), out -> husky_velocity_controller/cmd_vel_unstamped
- ekf_node               config/localization.yaml (real; use_sim_time true): odom -> base_link TF
- isaac_to_livox + fastlio_mapping (real fastlio_mid360_real.yaml) + lio_base_odom -> /odometry/lio
- ground_relative_cloud  /cloud_registered_body -> /cloud_ground_relative (z = height above local ground) for /scan
Every node runs on sim time.
"""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

REPO = Path(os.path.realpath(__file__)).parents[4]  # src/husky_isaac_bridge/launch -> repo (symlink-install)


def generate_launch_description():
    share = Path(get_package_share_directory('husky_isaac_bridge'))
    bringup = Path(get_package_share_directory('husky_bringup'))
    cfg = share / 'config'
    sim = {'use_sim_time': True}
    lio = LaunchConfiguration('lio')
    # robot/a300.urdf has plain absolute mesh paths (what Isaac's importer reads); RViz only loads file:// or
    # package:// URIs, so its RobotModel showed no meshes. Convert for robot_description only.
    urdf = (REPO / 'robot' / 'a300.urdf').read_text().replace('filename="/', 'filename="file:///')
    return LaunchDescription([
        DeclareLaunchArgument('lio', default_value='true', description='FAST-LIO + lio_base_odom'),
        DeclareLaunchArgument('static_map', default_value='false',
                              description='static identity map -> odom (when SLAM is off: slam:=false)'),
        Node(package='tf2_ros', executable='static_transform_publisher', name='map_to_odom',
             arguments=['--frame-id', 'map', '--child-frame-id', 'odom'], parameters=[sim],
             condition=IfCondition(LaunchConfiguration('static_map'))),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': urdf}, sim]),
        Node(package='husky_isaac_bridge', executable='base_controller',
             parameters=[str(cfg / 'base_controller.yaml')]),
        Node(package='twist_mux', executable='twist_mux',
             parameters=[str(cfg / 'twist_mux.yaml')],
             remappings=[('cmd_vel_out', '/husky_velocity_controller/cmd_vel_unstamped')]),
        Node(package='robot_localization', executable='ekf_node', name='ekf_node',
             parameters=[str(cfg / 'localization.yaml')]),
        Node(package='husky_isaac_bridge', executable='isaac_to_livox', parameters=[sim],
             condition=IfCondition(lio)),
        Node(package='fast_lio', executable='fastlio_mapping',
             parameters=[str(bringup / 'config' / 'fastlio_mid360_real.yaml'), sim],
             condition=IfCondition(lio)),
        Node(package='husky_bringup', executable='lio_base_odom', name='lio_base_odom',
             parameters=[{'odom_frame': 'odom', 'body_frame': 'livox_imu_link',
                          'publish_camera_init_tf': True}, sim],
             remappings=[('~/odom', '/odometry/lio')], condition=IfCondition(lio)),
        # /scan input for hilly terrain: height above the local ground (livox_slam_launch.py scan_cloud:=...)
        Node(package='husky_isaac_bridge', executable='ground_relative_cloud', parameters=[sim],
             remappings=[('cloud_in', '/cloud_registered_body'), ('cloud_out', '/cloud_ground_relative')],
             condition=IfCondition(lio)),
    ])
