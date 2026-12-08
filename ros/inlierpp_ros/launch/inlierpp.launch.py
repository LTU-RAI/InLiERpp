"""InLiER++ node.

    ros2 launch inlierpp_ros inlierpp.launch.py [params_file:=...] [config:=<inlierpp.yaml>] [robot:=a]
                                                [sensor:=...] [cloud_topic:=...] [world_frame:=...]
                                                [use_sim_time:=true]

Launch it with InLiERpp's venv active: the node imports inlierpp from it.  Each argument given overrides the
params file.  use_sim_time for bags played with --clock.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = ("config", "robot", "sensor", "cloud_topic", "world_frame")


def _setup(context):
    get = lambda name: LaunchConfiguration(name).perform(context)   # noqa: E731
    over = {a: get(a) for a in ARGS if get(a)}
    over["use_sim_time"] = get("use_sim_time").lower() == "true"
    return [Node(package="inlierpp_ros", executable="inlierpp_node", name="inlierpp", output="screen",
                 parameters=[get("params_file"), over])]


def generate_launch_description():
    share = get_package_share_directory("inlierpp_ros")
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=os.path.join(share, "config", "inlierpp_ros.yaml")),
        *[DeclareLaunchArgument(a, default_value="", description="overrides the params file") for a in ARGS],
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        OpaqueFunction(function=_setup),
    ])
