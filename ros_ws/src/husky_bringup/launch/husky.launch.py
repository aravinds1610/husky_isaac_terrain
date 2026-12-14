"""
Main Husky bringup launch file.

Includes:
- PS4 joystick teleoperation (optional, enable_joy, default OFF)
- Sensor array (optional, controlled by the with_sensors argument)

This starts teleop and sensors ONLY. It does not start the mobile base --
robot_state_publisher, ros2_control and the wheel controllers come from
`ros2 launch husky_base base.launch.py`, which must already be running for
`base_link` to exist and for /cmd_vel to reach the wheels.

There is ONE twist_mux on this robot: the base's (husky_control/twist_mux.yaml).
Nav2's velocity_smoother publishes /cmd_vel, which is that mux's "navigation"
channel (priority 5). Joystick teleop goes to /joy_teleop/cmd_vel (priority 10),
so the deadman always overrides navigation.

This file used to run a second, upstream twist_mux that forwarded Nav2's RAW
controller output (cmd_vel_nav) to /cmd_vel. The velocity_smoother publishes
/cmd_vel as well, so the wheels got raw and smoothed commands interleaved. The
upstream mux had no other job once the joystick moved to the base mux, so it
is gone.

JOYSTICK: exactly one joy stack may run, or two joy_nodes open the same pad
and publish to the same channel with different button maps. Pick ONE:

  * base.launch.py drives teleop (default) -> `export CPR_JOY_TYPE=ps4`
    (L1 deadman, R1 turbo) and leave enable_joy false here.
  * this file drives teleop (R1 deadman, config/ps4.config.yaml) ->
    `base.launch.py enable_joy:=false` and `enable_joy:=true` here.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


# Forwarded verbatim to sensor_array.launch.py.
SENSOR_ARGS = ('enable_lidar', 'enable_camera', 'enable_radar', 'enable_fast_lio')


def generate_launch_description():
    pkg_share = get_package_share_directory('husky_bringup')

    ps4_config = os.path.join(pkg_share, 'config', 'ps4.config.yaml')

    sensor_array_launch = PathJoinSubstitution([
        FindPackageShare('husky_bringup'), 'launch', 'sensor_array.launch.py'
    ])

    args = [
        DeclareLaunchArgument(
            'with_sensors', default_value='true',
            description='Launch sensor array along with base Husky functionality'),
        DeclareLaunchArgument(
            'enable_joy', default_value='false',
            description='Start the PS4 joy + teleop_twist_joy pair. Only with '
                        'husky_base base.launch.py enable_joy:=false, which '
                        'otherwise runs its own joy stack.'),
        DeclareLaunchArgument(
            'joy_device_id', default_value='0',
            description='Joystick index, i.e. N in /dev/input/jsN. ROS 2 joy takes '
                        'device_id, not the ROS 1 "dev" path.'),
    ] + [
        DeclareLaunchArgument(
            name, default_value='true',
            description='Forwarded to sensor_array.launch.py.')
        for name in SENSOR_ARGS
    ]

    return LaunchDescription(args + [
        # 1. Joy Node: Reads the PS4 Hardware
        Node(
            package='joy',
            executable='joy_node',
            name='joy_node',
            condition=IfCondition(LaunchConfiguration('enable_joy')),
            parameters=[{
                'device_id': ParameterValue(
                    LaunchConfiguration('joy_device_id'), value_type=int),
                'deadzone': 0.05,
                'autorepeat_rate': 20.0,
            }],
        ),

        # 2. Teleop Node: Joy -> the base twist_mux's joystick channel, which
        #    outranks navigation (husky_control/config/twist_mux.yaml).
        Node(
            package='teleop_twist_joy',
            executable='teleop_node',
            name='teleop_twist_joy_node',
            condition=IfCondition(LaunchConfiguration('enable_joy')),
            parameters=[ps4_config],
            remappings=[('/cmd_vel', '/joy_teleop/cmd_vel')]
        ),

        # 3. Sensor Array (conditional)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(sensor_array_launch),
            condition=IfCondition(LaunchConfiguration('with_sensors')),
            launch_arguments={
                name: LaunchConfiguration(name) for name in SENSOR_ARGS
            }.items(),
        ),
    ])
