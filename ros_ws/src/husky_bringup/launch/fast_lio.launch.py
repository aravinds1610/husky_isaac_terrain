"""
Launch FAST-LIO SLAM on the real Husky.

Differs from fast_lio's own mapping.launch.py defaults in two ways that matter
on hardware:

- `rviz` defaults to FALSE. fast_lio/mapping.launch.py defaults it to true, and
  on a headless robot RViz either dies or wastes CPU the LIO loop needs.
- The config comes from husky_bringup (fastlio_mid360_real.yaml), which turns
  off `pcd_save_en`. The sim config accumulates every frame in RAM until exit.

Set `rviz:=true` when running with a display attached.

It also starts `lio_base_odom` (husky_bringup), which hands FAST-LIO to the EKF.
FAST-LIO reports the pose of its IMU frame (`body` = `livox_imu_link`) relative to
its start pose (`camera_init`). The LiDAR sits on the sensor arch ~0.26 m behind
base_link, so that is not base_link's pose. lio_base_odom
reads the mount offset from the URDF, publishes the static
`odom -> camera_init` (= base_link -> livox_imu_link at start) and republishes
/Odometry at base_link on /odometry/lio, which the EKF fuses as `odom1`.

Before the sensor arch was modelled this file published an identity
`odom -> camera_init` and the EKF fused /Odometry directly. That is only right
for a LiDAR centred over base_link and facing forwards.

If something else already parents `camera_init` (e.g. a `map -> camera_init`
static as in the sim), pass `publish_camera_init_tf:=false`: a frame with two
parents breaks the tree.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    fast_lio_launch = PathJoinSubstitution([
        FindPackageShare('fast_lio'), 'launch', 'mapping.launch.py'
    ])
    config_path = PathJoinSubstitution([FindPackageShare('husky_bringup'), 'config'])

    return LaunchDescription([
        DeclareLaunchArgument(
            'rviz', default_value='false',
            description='Open RViz alongside FAST-LIO. Off by default: the robot '
                        'normally runs headless.'),
        DeclareLaunchArgument(
            'config_file', default_value='fastlio_mid360_real.yaml',
            description='FAST-LIO config, resolved inside husky_bringup/config.'),
        DeclareLaunchArgument(
            'publish_camera_init_tf', default_value='true',
            description='Have lio_base_odom publish the static '
                        '<camera_init_parent> -> camera_init TF.'),
        DeclareLaunchArgument(
            'camera_init_parent', default_value='odom',
            description='Parent frame for camera_init.'),

        DeclareLaunchArgument(
            'body_frame', default_value='livox_imu_link',
            description="URDF frame that FAST-LIO's `body` corresponds to (the "
                        'LiDAR IMU).'),

        Node(
            package='husky_bringup',
            executable='lio_base_odom',
            name='lio_base_odom',
            output='screen',
            parameters=[{
                'odom_frame': LaunchConfiguration('camera_init_parent'),
                'body_frame': LaunchConfiguration('body_frame'),
                'publish_camera_init_tf': ParameterValue(
                    LaunchConfiguration('publish_camera_init_tf'), value_type=bool),
            }],
            remappings=[('~/odom', '/odometry/lio')],
        ),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(fast_lio_launch),
            launch_arguments={
                'config_path': config_path,
                'config_file': LaunchConfiguration('config_file'),
                'rviz': LaunchConfiguration('rviz'),
                'use_sim_time': 'false',
            }.items(),
        ),
    ])
