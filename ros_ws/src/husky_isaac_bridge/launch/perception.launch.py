"""Sim perception into the costmaps (phase 4b). Needs base.launch.py (FAST-LIO's /cloud_registered_body, TF).

- depth_to_points: Isaac depth (32FC1 m, every 4th pixel) -> /oak/points (voxel_layer), as the real depthai
  driver publishes it
- aisens_inference fusion_node (model D, .venv python, config/fusion_isaac.yaml) -> /perception/mask
- aisens_projection semantic_projection (config/oak_isaac.yaml) -> /perception/{drivable,non_drivable}_points
"""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

REPO = Path(os.path.realpath(__file__)).parents[4]


def generate_launch_description():
    share = Path(get_package_share_directory('husky_isaac_bridge'))
    infer = Path(get_package_share_directory('aisens_inference'))
    proj = Path(get_package_share_directory('aisens_projection'))
    sim = {'use_sim_time': True}
    return LaunchDescription([
        DeclareLaunchArgument('model', default_value='true', description='run model D (GPU)'),
        # own node, not image_proc/depth_image_proc: their image_transport subscriptions are best-effort and
        # lose the 3.7 MB depth images (1-2 of 100 arrived, 2026-12-14)
        Node(package='husky_isaac_bridge', executable='depth_to_points', parameters=[{'decimation': 4}, sim]),
        Node(package='aisens_inference', executable='fusion_node', name='aisens_fusion_node',
             prefix=str(REPO / '.venv' / 'bin' / 'python'),
             # model D runs on the CPU (fusion_isaac.yaml device): 8 torch threads measured fastest
             # (300 ms/frame; 16 threads 356 ms)
             additional_env={'OMP_NUM_THREADS': '8'},
             parameters=[str(share / 'config' / 'fusion_isaac.yaml'),
                         {'model_dir': str(REPO / 'model_d'), 'core_path': str(infer / 'core')}, sim],
             condition=IfCondition(LaunchConfiguration('model'))),
        # for viewing only: the mask drawn on the camera frame it was computed from (/perception/overlay)
        Node(package='husky_isaac_bridge', executable='mask_overlay',
             condition=IfCondition(LaunchConfiguration('model'))),
        Node(package='aisens_projection', executable='semantic_projection', name='semantic_projection',
             parameters=[str(proj / 'config' / 'oak_isaac.yaml'), sim]),
    ])
