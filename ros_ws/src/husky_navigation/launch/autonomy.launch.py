"""
SLAM + Nav2 (+ optional frontier exploration and RViz) on top of a running robot.

    ros2 launch husky_navigation autonomy.launch.py [explore:=true] [rviz:=true]

Starts, in order:
  1. livox_slam_launch.py -- pointcloud_to_laserscan (/cloud_registered_body ->
     /scan) and slam_toolbox (/map + TF map -> odom)
  2. navigation_launch.py -- Nav2 (planner, controller, behaviours, smoother)
  3. explore.launch.py    -- explore_lite frontier exploration (explore:=true)
  4. RViz                 -- rviz:=true, only with a display attached

It does NOT start the base, the sensors or FAST-LIO. Those come from
husky_base/base.launch.py and husky_bringup/husky.launch.py (FAST-LIO is part of
the sensor array), or from robot.launch.py, which runs everything. This replaces
navigation_3d_launch.py, which started a second FAST-LIO next to the sensor
array's and no SLAM: no /scan, no map -> odom, and Nav2 never activated.

Nav2 waits for the map -> base_link TF on its own; explore is delayed so its
first goal does not race Nav2's lifecycle activation.
"""
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction,
                            TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def delayed(period_arg, actions, condition):
    """
    Build a TimerAction whose period is resolved NOW, not when the timer starts.

    TimerAction evaluates a substitution `period` lazily, against whatever
    launch configurations are current by then. Inside a scoped group (this file
    included from robot.launch.py) the group is already popped at that point
    and the lookup fails, which leaves launch waiting forever. Its actions do get
    a snapshot of the configurations, so only the period needs this.
    """
    return OpaqueFunction(function=lambda context: [TimerAction(
        period=float(LaunchConfiguration(period_arg).perform(context)),
        condition=condition, actions=actions)])


def generate_launch_description():
    nav = FindPackageShare('husky_navigation')
    use_sim_time = LaunchConfiguration('use_sim_time')

    def include(name, **launch_args):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([nav, 'launch', name])),
            launch_arguments=launch_args.items())

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument(
            'explore', default_value='false',
            description='Start explore_lite. Leave off for the first runs and send '
                        'single goals from RViz instead.'),
        DeclareLaunchArgument(
            'explore_delay', default_value='20.0',
            description='Seconds to wait before starting explore_lite (Nav2 '
                        'takes ~15-40 s to reach active).'),
        DeclareLaunchArgument('rviz', default_value='false',
                              description='Open RViz (needs a display).'),
        DeclareLaunchArgument(
            'params_file',
            default_value=PathJoinSubstitution([nav, 'config', 'navigation_params.yaml']),
            description='Nav2 parameters.'),

        include('livox_slam_launch.py', use_sim_time=use_sim_time),
        include('navigation_launch.py', use_sim_time=use_sim_time,
                params_file=LaunchConfiguration('params_file')),

        delayed('explore_delay',
                condition=IfCondition(LaunchConfiguration('explore')),
                actions=[include('explore.launch.py', use_sim_time=use_sim_time)]),

        Node(
            package='rviz2', executable='rviz2', name='rviz2', output='screen',
            condition=IfCondition(LaunchConfiguration('rviz')),
            arguments=['-d', PathJoinSubstitution([nav, 'config', 'nav2_3d.rviz'])],
            parameters=[{'use_sim_time': use_sim_time}]),
    ])
