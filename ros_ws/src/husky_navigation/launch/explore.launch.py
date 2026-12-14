"""
Autonomous frontier exploration (explore_lite) for the Husky playpen demo.

Run this AFTER the robot bringup and Nav2 are active:
    ros2 launch husky_navigation explore.launch.py

explore_lite finds frontiers (map/unknown boundaries) on the Nav2 global costmap
and sends them as NavigateToPose goals, so Nav2 drives the robot there and
slam_toolbox + FAST-LIO keep mapping. It stops when no reachable frontier remains.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params = PathJoinSubstitution(
        [FindPackageShare('husky_navigation'), 'config', 'explore_params.yaml']
    )

    explore_node = Node(
        package='explore_lite',
        executable='explore',
        name='explore_node',
        output='screen',
        parameters=[params, {'use_sim_time': ParameterValue(
            LaunchConfiguration('use_sim_time'), value_type=bool)}],
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        explore_node,
    ])
