"""
Launch the Livox MID-360 driver on the real Husky.

Drives `livox_ros_driver2_node` directly rather than including the vendored
`launch_ROS2/msg_MID360_launch.py`, for two reasons:

1. That file ships only with the FULL driver. The workspace default is a
   msgs-only `livox_ros_driver2` (so FAST-LIO builds without the Livox SDK),
   and including a path that does not exist kills the whole bringup.
2. Its `xfer_format = 0` publishes PointCloud2, but FAST-LIO's mid360 config
   sets `preprocess.lidar_type: 1` (AVIA), which subscribes to
   livox_ros_driver2/CustomMsg. PointCloud2 never reaches it and FAST-LIO sits
   silent with no odometry. `xfer_format` here defaults to 1 to match.

Network + extrinsic settings live in husky_bringup/config/MID360_config.json.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_config = os.path.join(
        get_package_share_directory('husky_bringup'),
        'config',
        'MID360_config.json',
    )

    # Substitutions resolve to strings; the driver declares these as int/double.
    xfer_format = ParameterValue(
        LaunchConfiguration('xfer_format'), value_type=int)
    frame_id = LaunchConfiguration('lidar_frame_id')
    user_config_path = LaunchConfiguration('livox_config')
    publish_freq = ParameterValue(
        LaunchConfiguration('publish_freq'), value_type=float)

    return LaunchDescription([
        DeclareLaunchArgument(
            'xfer_format', default_value='1',
            description='0 = PointCloud2, 1 = Livox CustomMsg. FAST-LIO '
                        '(lidar_type 1) requires 1.'),
        DeclareLaunchArgument(
            'lidar_frame_id', default_value='livox_frame',
            description='TF frame stamped on /livox/lidar and /livox/imu.'),
        DeclareLaunchArgument(
            'livox_config', default_value=default_config,
            description='Path to MID360_config.json (host/lidar IPs).'),
        DeclareLaunchArgument(
            'publish_freq', default_value='10.0',
            description='Point cloud publish rate in Hz.'),

        Node(
            package='livox_ros_driver2',
            executable='livox_ros_driver2_node',
            name='livox_lidar_publisher',
            output='screen',
            parameters=[{
                'xfer_format': xfer_format,
                'multi_topic': 0,          # single LiDAR -> /livox/lidar
                'data_src': 0,             # 0 = live LiDAR
                'publish_freq': publish_freq,
                'output_data_type': 0,
                'frame_id': frame_id,
                'lvx_file_path': '',       # unused when data_src = 0
                'user_config_path': user_config_path,
                'cmdline_input_bd_code': 'livox0000000001',
            }],
        ),
    ])
