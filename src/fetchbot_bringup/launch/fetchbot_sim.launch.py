#!/usr/bin/env python3
"""Main simulation bringup launch file for the Autonomous Frontier Fetch-Bot."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    use_sim_time = LaunchConfiguration('use_sim_time')
    use_sim_time_bool = ParameterValue(use_sim_time, value_type=bool)

    tb3_gazebo_dir = get_package_share_directory('turtlebot3_gazebo')
    slam_toolbox_dir = get_package_share_directory('slam_toolbox')
    nav2_bringup_dir = get_package_share_directory('nav2_bringup')
    fetchbot_bringup_dir = get_package_share_directory('fetchbot_bringup')

    rviz_config_file = os.path.join(fetchbot_bringup_dir, 'rviz', 'fetchbot.rviz')
    red_target_sdf = os.path.join(fetchbot_bringup_dir, 'models', 'red_target.sdf')
    blue_distractor_sdf = os.path.join(fetchbot_bringup_dir, 'models', 'blue_distractor.sdf')

    set_tb3_model = SetEnvironmentVariable('TURTLEBOT3_MODEL', 'waffle_pi')

    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation (Gazebo) clock if true',
    )

    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(tb3_gazebo_dir, 'launch', 'turtlebot3_world.launch.py')
        ),
        launch_arguments={'use_sim_time': use_sim_time}.items(),
    )

    slam_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(slam_toolbox_dir, 'launch', 'online_async_launch.py')
        ),
        launch_arguments={'use_sim_time': use_sim_time}.items(),
    )

    nav2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(nav2_bringup_dir, 'launch', 'navigation_launch.py')
        ),
        launch_arguments={'use_sim_time': use_sim_time}.items(),
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config_file],
        parameters=[{'use_sim_time': use_sim_time_bool}],
    )

    spawn_red_target = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        name='spawn_red_target',
        output='screen',
        arguments=[
            '-entity', 'red_target',
            '-file', red_target_sdf,
            '-x', '1.6',
            '-y', '-0.5',
            '-z', '0.15',
        ],
    )

    spawn_blue_distractor = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        name='spawn_blue_distractor',
        output='screen',
        arguments=[
            '-entity', 'blue_distractor',
            '-file', blue_distractor_sdf,
            '-x', '-1.5',
            '-y', '0.6',
            '-z', '0.15',
        ],
    )

    delayed_target_spawners = TimerAction(
        period=5.0,
        actions=[
            spawn_red_target,
            spawn_blue_distractor,
        ],
    )

    frontier_detector_node = Node(
        package='fetchbot_core',
        executable='frontier_detector',
        name='frontier_detector',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time_bool}],
    )

    target_detector_node = Node(
        package='fetchbot_core',
        executable='target_detector',
        name='target_detector',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time_bool}],
    )

    mission_bt_node = Node(
        package='fetchbot_core',
        executable='mission_bt',
        name='mission_bt',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time_bool}],
    )

    delayed_fetchbot_nodes = TimerAction(
        period=10.0,
        actions=[
            frontier_detector_node,
            target_detector_node,
            mission_bt_node,
        ],
    )

    return LaunchDescription([
        set_tb3_model,
        declare_use_sim_time,
        gazebo_launch,
        slam_launch,
        nav2_launch,
        rviz_node,
        delayed_target_spawners,
        delayed_fetchbot_nodes,
    ])
