"""Start the Step-Scope driver and gait analyzer.

    ros2 launch step_scope_ros step_scope.launch.py host:=192.168.1.42
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('host', default_value='172.20.10.2', description='insole IP'),
        DeclareLaunchArgument('port', default_value='5055', description='insole TCP port'),
        Node(
            package='step_scope_ros',
            executable='insole_driver',
            output='screen',
            parameters=[{
                'host': ParameterValue(LaunchConfiguration('host'), value_type=str),
                'port': ParameterValue(LaunchConfiguration('port'), value_type=int),
            }],
        ),
        Node(package='step_scope_ros', executable='gait_analyzer', output='screen'),
    ])
