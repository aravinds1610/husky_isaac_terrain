"""Camera + radar + LiDAR fusion (model D): publishes the drivable-ground mask.

    ros2 launch aisens_inference fusion_node.launch.py [python_bin:=<venv>/bin/python]

Output is /perception/mask (mono8 0/255, RGB header), the input of aisens_projection.

python_bin runs the node. torch is not a ROS package, so if it lives in a virtual
environment, point this at that environment's python. model_dir holds model.pth and
config_used.py (not in git, copy them to the robot by hand).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ARGS = {
    'device': 'cuda:0',
    'image_topic': '/oak/rgb/image_raw',
    'lidar_topic': '/cloud_registered_body',
    'radar_topic': '/off_highway_premium_radar_driver/locations',
    'mask_topic': '/perception/mask',
    'use_radar': 'true',
}


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()] + [
            DeclareLaunchArgument(
                'model_dir',
                default_value=PathJoinSubstitution(
                    [EnvironmentVariable('HOME'), 'husky_nav_ws', 'src', 'percpetion_model'])),
            DeclareLaunchArgument('python_bin', default_value='/usr/bin/python3'),
            DeclareLaunchArgument('use_sim_time', default_value='false'),
            Node(package='aisens_inference', executable='fusion_node', name='aisens_fusion_node',
                 output='screen', prefix=LaunchConfiguration('python_bin'),
                 parameters=[
                     {k: LaunchConfiguration(k) for k in (*ARGS, 'model_dir')},
                     {'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'),
                                                     value_type=bool)}]),
        ])
