"""
Launch file for Livox LiDAR SLAM mapping with slam_toolbox.

Converts Livox 3D pointcloud to 2D LaserScan for use with slam_toolbox,
providing the same workflow as with a 2D LiDAR.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def slam_lifecycle_manager(use_sim_time, condition=None):
    """
    Configure and activate slam_toolbox, a lifecycle node since Jazzy.

    A node nobody activates runs silently: no /map and no map -> odom. Launch's own lifecycle
    events miss the transition when many nodes start at once; the manager waits for the service.
    """
    return Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_slam',
        output='screen',
        condition=condition,
        parameters=[{'use_sim_time': use_sim_time,
                     'autostart': True,
                     'node_names': ['slam_toolbox']}])


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time')
    slam_params_file = LaunchConfiguration('slam_params_file')
    scan_cloud = LaunchConfiguration('scan_cloud')
    slam = LaunchConfiguration('slam')

    # Launch arguments
    declare_use_sim_time_argument = DeclareLaunchArgument(
        'use_sim_time',
        default_value='false',
        description='Use simulation/Gazebo clock')

    declare_slam_params_file_cmd = DeclareLaunchArgument(
        'slam_params_file',
        default_value=os.path.join(get_package_share_directory('husky_navigation'),
                                   'config', 'slam_params.yaml'),
        description='Full path to the ROS2 parameters file for slam_toolbox')

    # Sim (husky_isaac_terrain) sets this to husky_isaac_bridge's ground-relative cloud: on hilly terrain
    # the flat base_footprint slice below sees rising slopes as walls. The real robot keeps the default.
    declare_scan_cloud_cmd = DeclareLaunchArgument(
        'scan_cloud', default_value='/cloud_registered_body',
        description='PointCloud2 that pointcloud_to_laserscan slices into /scan')

    # Sim (husky_isaac_terrain) sets false and publishes a static map -> odom instead: in its open obstacle
    # field the scan slice holds a few scattered rocks and trunks, and slam_toolbox's map -> odom drifted 1.0 m
    # in 36 m while the FAST-LIO/EKF odom was within 0.07 m (2026-12-14). Real robot: default.
    declare_slam_cmd = DeclareLaunchArgument(
        'slam', default_value='true', description='Run slam_toolbox (map -> odom)')

    # Convert the LiDAR cloud to a 2D LaserScan.
    # Input is FAST-LIO's /cloud_registered_body (PointCloud2, frame `body`), not
    # /livox/lidar: on the robot the Livox driver publishes livox_ros_driver2/
    # CustomMsg there (xfer_format 1, which FAST-LIO needs), and this node only
    # reads PointCloud2, so /scan would stay empty. `body` resolves to base_link
    # through odom -> camera_init -> body.
    # The slice is taken in base_footprint (ground), robot height only. It used
    # to be -0.1..0.5 m around livox_frame, which with the LiDAR on the sensor
    # arch (~0.92 m above ground) only covered 0.82..1.42 m above the floor.
    # The MID-360 looks at most 7 deg down, so from the arch it cannot see a
    # 0.3 m obstacle closer than ~5 m at all; near, low obstacles have to come
    # from the OAK-D voxel layer.
    pointcloud_to_laserscan_node = Node(
        package='pointcloud_to_laserscan',
        executable='pointcloud_to_laserscan_node',
        name='pointcloud_to_laserscan',
        parameters=[{
            'target_frame': 'base_footprint',
            'transform_tolerance': 0.01,
            'min_height': 0.15,      # above the floor: skip ground returns
            'max_height': 1.0,       # up to the top of the sensor arch
            'angle_min': -3.14159,   # Full 360° scan
            'angle_max': 3.14159,
            'angle_increment': 0.00436,  # ~0.25° resolution
            'scan_time': 0.1,
            'range_min': 0.3,        # Min range 30cm
            'range_max': 100.0,      # Max range 100m (Mid360 spec)
            'use_inf': True,
            'inf_epsilon': 1.0,
        }],
        remappings=[
            ('cloud_in', scan_cloud),
            ('scan', '/scan')
        ],
        output='screen'
    )

    # SLAM Toolbox in mapping mode
    slam_toolbox_node = Node(
        condition=IfCondition(slam),
        package='slam_toolbox',
        executable='async_slam_toolbox_node',
        name='slam_toolbox',
        output='screen',
        parameters=[
            slam_params_file,
            {
                'use_sim_time': use_sim_time,
                'mode': 'mapping',  # Force mapping mode
                'use_lifecycle_manager': True,
            }
        ]
    )

    return LaunchDescription([
        declare_use_sim_time_argument,
        declare_slam_params_file_cmd,
        declare_scan_cloud_cmd,
        declare_slam_cmd,
        pointcloud_to_laserscan_node,
        slam_toolbox_node,
        slam_lifecycle_manager(use_sim_time, IfCondition(slam)),
    ])
