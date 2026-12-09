"""InLiER++ node, with InLiERpp's live viewer (the default; viewer:=false: none) or RViz (rviz:=true).

    ros2 launch inlierpp_ros inlierpp.launch.py [params_file:=...] [config:=<inlierpp.yaml>] [robot:=a]
                                                [sensor:=...] [cloud_topic:=...] [world_frame:=...]
                                                [publish_<topic>:=true|false] [marker_sigma:=...]
                                                [marker_covariance:=support|position]
                                                [viewer:=false] [rviz:=true] [use_sim_time:=true]

Launch it with InLiERpp's venv active: the node imports inlierpp from it.  Each argument given overrides the
params file.  use_sim_time for bags played with --clock.  RViz shows the input scan, the keyframes and the
closures in the world frame (a copy of rviz/inlierpp.rviz with the frame and the robot's topics filled in).
"""
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = ("config", "robot", "sensor", "cloud_topic", "world_frame", "marker_covariance")
#: bool parameters, given only when set: one per optional topic (the node's TOPICS)
FLAGS = tuple(f"publish_{t}" for t in ("keyframes", "closures", "gelifish_scan", "gelifish_keypoints",
                                       "gelifish_keypoints_global", "gelifish_markers", "gelifish_markers_global",
                                       "descriptor")) + ("viewer", "input_reliable")


def _robot(p: dict) -> str:
    """The robot name the node will use: its robot parameter, or else the InLiERpp YAML's (sensor override first)."""
    if p.get("robot") or not p.get("config"):
        return p.get("robot") or ""
    data = yaml.safe_load(open(os.path.expanduser(p["config"]))) or {}
    over = ((data.get("sensors") or {}).get(p.get("sensor")) or {}).get("inlierpp") or {}
    return over.get("robot") or (data.get("inlierpp") or {}).get("robot") or ""


def _setup(context):
    get = lambda name: LaunchConfiguration(name).perform(context)   # noqa: E731
    over = {a: get(a) for a in ARGS if get(a)}
    over.update({a: get(a).lower() == "true" for a in FLAGS if get(a)})
    if get("marker_sigma"):
        over["marker_sigma"] = float(get("marker_sigma"))
    sim_time = get("use_sim_time").lower() == "true"
    params_file = get("params_file")
    actions = [Node(package="inlierpp_ros", executable="inlierpp_node", name="inlierpp", output="screen",
                    parameters=[params_file, {**over, "use_sim_time": sim_time}])]
    if get("rviz").lower() == "true":
        p = {**(yaml.safe_load(open(params_file)).get("/**", {}).get("ros__parameters", {})), **over}
        ns = "/".join(filter(None, ("", _robot(p), "inlierpp")))
        share = get_package_share_directory("inlierpp_ros")
        text = (open(os.path.join(share, "rviz", "inlierpp.rviz")).read()
                .replace("__WORLD__", p.get("world_frame", "camera_init"))
                .replace("__CLOUD__", p.get("cloud_topic", "/cloud_registered_body"))
                .replace("__NS__", ns))
        with tempfile.NamedTemporaryFile("w", suffix=".rviz", prefix="inlierpp_", delete=False) as f:
            f.write(text)
        actions.append(Node(package="rviz2", executable="rviz2", name="inlierpp_rviz", arguments=["-d", f.name],
                            parameters=[{"use_sim_time": sim_time}], output="log"))
    return actions


def generate_launch_description():
    share = get_package_share_directory("inlierpp_ros")
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=os.path.join(share, "config", "inlierpp_ros.yaml")),
        *[DeclareLaunchArgument(a, default_value="", description="overrides the params file") for a in ARGS + FLAGS + ("marker_sigma",)],
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        OpaqueFunction(function=_setup),
    ])
