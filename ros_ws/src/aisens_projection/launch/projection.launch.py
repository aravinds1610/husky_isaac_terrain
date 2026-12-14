"""Semantic projection: AISENS mask + OAK depth -> drivable / non-drivable clouds.

    ros2 launch aisens_projection projection.launch.py

Starts only our half of the perception chain. The mask itself comes from
aisens_inference's fusion_node (/perception/mask); until it publishes, this
node idles and both clouds stay silent, which the costmap treats as "no
semantic information" -- navigation still works on LiDAR + OAK geometry.

Outputs feed the Nav2 `semantic_layer` (husky_navigation navigation_params.yaml):
  /perception/drivable_points      clearing only
  /perception/non_drivable_points  marking only
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=PathJoinSubstitution(
                [FindPackageShare('aisens_projection'), 'config', 'oak_lr.yaml']),
            description='semantic_projection parameters (topics, depth_scale, ranges).'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),

        Node(
            package='aisens_projection',
            executable='semantic_projection',
            name='semantic_projection',
            output='screen',
            parameters=[LaunchConfiguration('params_file'),
                        {'use_sim_time': ParameterValue(
                            LaunchConfiguration('use_sim_time'), value_type=bool)}],
        ),
    ])
