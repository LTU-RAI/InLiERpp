# ROS 2

`ros/` holds two ROS 2 (Jazzy) packages: `inlierpp_msgs` (the `Uplink` message) and `inlierpp_ros` (the node). The node runs the same loop as the library ([As a library](../README.md#as-a-library)).

## Build and launch

The repository goes in a workspace's `src/` as it is: colcon finds only these two (`modules/` carries `COLCON_IGNORE`).
Build them without the venv active, then run with the venv active, since the node imports `inlierpp` from it:

```bash
cd ~/ros2_ws && source /opt/ros/jazzy/setup.bash
colcon build --packages-select inlierpp_msgs inlierpp_ros && source install/setup.bash
source src/InLiERpp/.venv/bin/activate
ros2 launch inlierpp_ros inlierpp.launch.py config:=$PWD/src/InLiERpp/config/inlierpp.yaml robot:=a \
    cloud_topic:=/cloud_registered_body world_frame:=camera_init [rviz:=true] [use_sim_time:=true]
```

The node opens InLiERpp's live viewer by default (`inlierpp.viz`, as `python -m inlierpp.viz` draws a recorded run; see [Viewer](../docs/viewer.md)), on its own pipeline. `viewer:=false` runs it without, as on a robot. Without a display it runs without the viewer anyway, and closing the window leaves the node running. It is live: no pause, step or fps cap, so it never holds the pipeline.

`rviz:=true` also opens RViz, with `ros/inlierpp_ros/rviz/inlierpp.rviz`.

## Input and settings

- **Input**: a deskewed PointCloud2 in the sensor's frame, with its pose from TF (`world_frame` ← the cloud's frame at its stamp), as for GeLiFiSH's node. Examples are FAST-LIO's `/cloud_registered_body` with `camera_init`, or GLIM's deskewed points. A scan without a pose is skipped.
- **Settings**: the pipeline's settings come from InLiERpp's own YAML (`config`, plus `sensor` for its per-sensor overrides), not from ROS parameters. The node's own parameters (topic, frame, QoS) are in `ros/inlierpp_ros/config/inlierpp_ros.yaml`.
- **Robot name**: `inlierpp.robot` in the YAML, or the `robot` argument, names the robot. Its topics go under `<robot>/inlierpp/`, relative to the node's namespace. It is not part of the uplink or its key.

## Topics

| topic | type | content |
|---|---|---|
| `<robot>/inlierpp/uplink` | `inlierpp_msgs/Uplink` | the stream ([PROTOCOL.md](../PROTOCOL.md)), one `payload` per message, in order: the stream key (4 bytes, `u4`), then one keyframe message per new keyframe (never under 39 bytes, so a 4-byte message is always a key, and a restarted node starts a new stream). Reliable, transient local, keep all: a reader that starts late gets the whole stream. ROS adds 8 bytes per message (CDR header, array length) |
| `<robot>/inlierpp/keyframes` | `geometry_msgs/PoseArray` | every keyframe's pose so far |
| `<robot>/inlierpp/closures` | `visualization_msgs/MarkerArray` | the robot's loop closures so far, as lines between their keyframes |
| `<robot>/inlierpp/gelifish/scan` | `sensor_msgs/PointCloud2` | the preprocessed scan, `x y z ground moving`, in the input's frame |
| `<robot>/inlierpp/gelifish/keypoints` | `sensor_msgs/PointCloud2` | the persistent keypoints this scan observed, `x y z id logodds shape_ok`, in `world_frame` |
| `<robot>/inlierpp/gelifish/keypoints_global` | `sensor_msgs/PointCloud2` | every persistent keypoint so far, the same fields |
| `<robot>/inlierpp/gelifish/markers`, `.../markers_global` | `visualization_msgs/MarkerArray` | those keypoints' covariance ellipsoids (`marker_covariance`: `support` or `position`, at `marker_sigma` standard deviations), coloured by shape class as GeLiFiSH draws them: linear cyan, planar green, scatter orange |
| `<robot>/inlierpp/descriptor` | `sensor_msgs/Image` | each new keyframe's InLiER descriptor, its H histogram, R MINT row and A BEAM elevation stacked (rgb8), as the viewer draws them |

Every topic but the uplink has its own switch, `publish_<topic>` with `/` as `_` (e.g. `publish_gelifish_markers:=true`), in the params file or as a launch argument. `keyframes` and `closures` are on by default and latched. The rest are off, and each is built only while something subscribes to it. `markers_global` builds one marker per keypoint of the map every scan, in Python: on HeLiPR it roughly doubles the time per scan once the map holds a few thousand keypoints.

## Shutdown

On SIGINT (Ctrl+C) or SIGTERM the node finishes at the next scan boundary: it builds the candidates still queued (`Pipeline.finish`), sends their keyframes, and waits up to 3 s for every reader to acknowledge the stream before it exits.

## Replay check

`ros/inlierpp_ros/test/replay_check.py` replays a HeLiPR stretch through the node, stops it, and checks its whole stream against the offline pipeline byte for byte (key, keyframe messages, and finish's).
