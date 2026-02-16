from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    model_path_arg = DeclareLaunchArgument("model_path", default_value="")
    params_arg = DeclareLaunchArgument("params_file", default_value="")

    params_file = LaunchConfiguration("params_file")

    bridge_node = Node(
        package="drone_ai_stack",
        executable="airsim_bridge",
        name="airsim_bridge",
        output="screen",
        parameters=[params_file],
    )

    policy_node = Node(
        package="drone_ai_stack",
        executable="policy_controller",
        name="policy_controller",
        output="screen",
        parameters=[params_file, {"model_path": LaunchConfiguration("model_path")}],
    )

    mission_node = Node(
        package="drone_ai_stack",
        executable="mission_manager",
        name="mission_manager",
        output="screen",
        parameters=[params_file],
    )

    return LaunchDescription([model_path_arg, params_arg, bridge_node, policy_node, mission_node])
