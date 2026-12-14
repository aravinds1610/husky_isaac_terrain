"""
Accessory sensors for the Husky base bringup.

husky_base/launch/base.launch.py unconditionally includes
`husky_bringup/launch/accessories.launch.py`, matching the upstream Clearpath
layout. The file was missing from this workspace, so `ros2 launch husky_base
base.launch.py` aborted before starting a single node. This restores it.

`with_sensors` defaults to FALSE on purpose. On this robot the accessories are
the sensor array, and husky.launch.py already owns it via its own
`with_sensors` argument. Launching both at once would start two copies of every
driver and two static TF publishers per frame. Bring the base up first, then the
sensors:

    ros2 launch husky_base base.launch.py          # base only
    ros2 launch husky_bringup husky.launch.py      # teleop + sensor array

Pass `with_sensors:=true` only if base.launch.py is your single entry point.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    sensor_array_launch = PathJoinSubstitution([
        FindPackageShare('husky_bringup'), 'launch', 'sensor_array.launch.py'
    ])

    return LaunchDescription([
        DeclareLaunchArgument(
            'with_sensors', default_value='false',
            description='Also start the sensor array. Leave false when '
                        'husky_bringup/husky.launch.py is starting it.'),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(sensor_array_launch),
            condition=IfCondition(LaunchConfiguration('with_sensors')),
        ),
    ])
