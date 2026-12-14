"""RViz for the sim (config/nav2_3d_sim.rviz: no /map display, reliable image and cloud displays)."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    cfg = Path(get_package_share_directory('husky_isaac_bridge')) / 'config' / 'nav2_3d_sim.rviz'
    return LaunchDescription([
        Node(package='rviz2', executable='rviz2', name='rviz2', arguments=['-d', str(cfg)],
             parameters=[{'use_sim_time': True}]),
    ])
