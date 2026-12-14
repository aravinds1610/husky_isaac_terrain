"""
Launch file for off_highway_premium_radar with Husky custom config.

The sensor model carries two radars on the sensor arch, `left_radar_link` and
`right_radar_link`. premium_radar_driver.yaml holds the network settings of ONE
sensor, so this starts one driver instance for `radar_name` and stamps its
output with `<radar_name>_link`. A second radar needs its own instance with its
own sensor_ip.

The detections are published on /off_highway_premium_radar_driver/locations
(`locations_topic`), the driver's stock node name. That is the topic the
data_pipeline recordings, aisens_data_saver and aisens_inference all use, so
the inference node works with its default radar_topic. Without the remap the
topic would follow the node name (/left_radar/locations) and inference would
wait for radar forever. A second radar needs its own locations_topic.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config_path = os.path.join(
        get_package_share_directory('husky_bringup'),
        'config',
        'premium_radar_driver.yaml'
    )
    radar_name = LaunchConfiguration('radar_name')
    locations_topic = LaunchConfiguration('locations_topic')

    return LaunchDescription([
        DeclareLaunchArgument(
            'radar_name', default_value='left_radar',
            description='Which arch radar this is (left_radar / right_radar); '
                        'sets the node name and frame_id <radar_name>_link.'),
        DeclareLaunchArgument(
            'locations_topic',
            default_value='/off_highway_premium_radar_driver/locations',
            description='Where the detections (PointCloud2) are published. The '
                        'default is what aisens_inference subscribes to.'),

        Node(
            package='off_highway_premium_radar',
            executable='driver',
            name=radar_name,
            parameters=[config_path, {'frame_id': [radar_name, '_link']}],
            remappings=[('~/locations', locations_topic)],
            output='screen',
        ),
    ])
