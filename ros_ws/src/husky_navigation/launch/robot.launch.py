"""
The whole real Husky in one launch.

Base, sensors, FAST-LIO, perception projection, SLAM, Nav2 and (optionally) frontier
exploration.

    export CPR_JOY_TYPE=ps4            # base joystick config (L1 deadman, R1 turbo)
    ros2 launch husky_navigation robot.launch.py [explore:=true] [rviz:=true] \
        [inference:=true python_bin:=<env with torch>/bin/python]

Order and timing:
  t=0      husky_base/base.launch.py      robot_state_publisher (all sensor frames
                                          are URDF links), ros2_control, EKF, the
                                          one twist_mux, joystick teleop
  t=0      husky_bringup/husky.launch.py  Livox, OAK-D LR, radar, FAST-LIO +
                                          lio_base_odom (enable_joy:=false: the
                                          base already runs the joy stack)
  t=0      aisens_projection              mask + OAK depth -> drivable /
                                          non-drivable clouds (idles until
                                          /perception/mask publishes)
  t=0      aisens_inference               inference:=true only. RGB + LiDAR + radar
                                          -> /perception/mask
  t=nav_delay  autonomy.launch.py         /scan + slam_toolbox, Nav2,
                                          explore_lite (explore:=true)

nav_delay gives FAST-LIO time to initialise on the Livox IMU before
slam_toolbox starts consuming /scan. Nav2 itself also waits for the map ->
base_link TF, so a longer delay is harmless.

For bring-up debugging run the pieces separately instead (README, "Run").
"""
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

SENSOR_ARGS = ('enable_lidar', 'enable_camera', 'enable_radar')


def include(pkg, name, condition=None, **launch_args):
    """
    Include a launch file that sees ONLY launch_args.

    IncludeLaunchDescription does not scope launch configurations: every
    DeclareLaunchArgument in an included file sets a value in the shared
    context. oakd_camera.launch.py and projection.launch.py both declare
    `params_file`, which would then win over navigation_launch.py's own default
    and hand Nav2 a camera config; our `rviz` would open FAST-LIO's RViz too.
    A non-forwarding group isolates each include in both directions.
    """
    return GroupAction(
        [IncludeLaunchDescription(PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare(pkg), 'launch', name])))],
        forwarding=False,
        launch_configurations=launch_args,
        condition=condition)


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
    arg = LaunchConfiguration
    args = [
        DeclareLaunchArgument('explore', default_value='false',
                              description='Start explore_lite frontier exploration.'),
        DeclareLaunchArgument('rviz', default_value='false',
                              description='Open RViz (needs a display).'),
        DeclareLaunchArgument('navigation', default_value='true',
                              description='Start SLAM + Nav2. false = drive by '
                                          'joystick with sensors only.'),
        DeclareLaunchArgument('projection', default_value='true',
                              description='Start aisens_projection (semantic '
                                          'ground layer input).'),
        DeclareLaunchArgument('inference', default_value='false',
                              description='Start the AISENS fusion node. Off by default: '
                                          'it needs torch and the model files, and '
                                          'navigation runs without it.'),
        DeclareLaunchArgument('python_bin', default_value='/usr/bin/python3',
                              description='Python with torch, for inference:=true.'),
        DeclareLaunchArgument('nav_delay', default_value='10.0',
                              description='Seconds before SLAM + Nav2 start.'),
    ] + [
        DeclareLaunchArgument(name, default_value='true',
                              description='Forwarded to husky_bringup sensor_array.')
        for name in SENSOR_ARGS
    ]

    return LaunchDescription(args + [
        include('husky_base', 'base.launch.py', enable_joy='true'),
        include('husky_bringup', 'husky.launch.py', enable_joy='false',
                enable_fast_lio='true',
                **{name: arg(name) for name in SENSOR_ARGS}),
        include('aisens_projection', 'projection.launch.py',
                condition=IfCondition(arg('projection'))),
        include('aisens_inference', 'fusion_node.launch.py',
                condition=IfCondition(arg('inference')), python_bin=arg('python_bin')),
        delayed('nav_delay',
                condition=IfCondition(arg('navigation')),
                actions=[include('husky_navigation', 'autonomy.launch.py',
                                 explore=arg('explore'), rviz=arg('rviz'))]),
    ])
