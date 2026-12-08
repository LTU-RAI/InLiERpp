# InLiER++

One robot's front-end. Registered scans go in. Keyframes, loop closures and uplink payloads for the server come out.

- [GeLiFiSH](https://github.com/LTU-RAI/GeLiFiSH) tracks persistent keypoints over a rolling map.
- [opt-key](https://github.com/LTU-RAI/opt-key) (MSA) decides which candidates become keyframes. Its redundancy term scores candidates with InLiER's MINT.
- [InLiER](https://github.com/LTU-RAI/InLiER) tokenises each keyframe's tracks, then retrieves and verifies the robot's own loop closures.
- `inlierpp.Uplink` turns each new keyframe into one `bytes` payload ([PROTOCOL.md](PROTOCOL.md)).

The server (CoMMerge++) and the system that runs robots and server together (Tok2Me) live in their own repos.

## Install

```bash
git clone --recursive https://github.com/LTU-RAI/InLiERpp && cd InLiERpp
python3 -m venv .venv && . .venv/bin/activate           # every command below, and every run, in it
pip install scikit-build-core pybind11 cmake ninja      # GeLiFiSH builds without isolation
pip install --no-build-isolation modules/GeLiFiSH/python
pip install modules/InLiER modules/opt-key
pip install -e .                                         # ".[viz]": the live viewer too
```

GeLiFiSH and InLiER compile their C++ cores during `pip install` (`sudo apt install build-essential cmake libeigen3-dev python3-venv`).
None of the three modules is on PyPI: install them from `modules/` before InLiERpp.

Use a venv of its own, not the system Python (which Ubuntu marks externally managed) or a user install (`~/.local` is loaded by every system-Python process, ROS's included).
The server (CoMMergepp) has its own copy of InLiER under the same package name, so it needs a separate env too: the last install into a shared env would replace the other's InLiER without a warning.

The submodules are pinned: GeLiFiSH `v1.0.1`, InLiER `v1.2.0`, opt-key `v1.0.0`.

## Use

```python
import inlierpp

cfg = inlierpp.load("config/inlierpp.yaml", sensor="Ouster")   # None: every default
pl, up = inlierpp.Pipeline(cfg), inlierpp.Uplink(cfg)
send_key(up.key)                                    # u4: the server checks it against its own
for points, T_ws, stamp in scans:                  # sensor-frame points, sensor -> world pose
    closures = pl.update(points, T_ws, stamp)
    for payload in up.messages(pl, closures):      # one per new keyframe
        send(payload)
closures = pl.finish()
for payload in up.messages(pl, closures):
    send(payload)
```

`config/inlierpp.yaml` lists every key with its default. On ROS 2, the node in `ros/` runs this same loop ([ROS 2](#ros-2)).

## Viewer

One robot over a recorded sequence, drawn as it runs: GeLiFiSH's map, scan and tracks, with the keyframes, closures, MSA's window and the descriptor images on top.

```bash
pip install -e ".[viz]"
python -m inlierpp.viz --seq ~/data/helipr/Town3/Deskewed_LiDAR/Ouster --poses ~/data/helipr/Town3/fast_lio/Ouster_poses.npy --frames 0- --config config/inlierpp.yaml
python -m inlierpp.viz --seq <folder of .bin scans> --poses <poses file> --config config/inlierpp.yaml
```

`--seq` is any folder of `.bin` scans (float32 x y z i) with its poses in `--poses`: a `.npy` of one 4×4 pose per scan, text rows of 12 (KITTI 3x4), one per scan, or text rows of 8 (TUM `t x y z qx qy qz qw`), nearest in time. A dataset's sequence (SemanticKITTI layout, HeLiPR session) runs on its ground truth unless `--poses` gives others; then its ground truth is drawn beside them. `--sensor` picks the config's per-sensor overrides (default: the scan folder's name).
The window opens paused on the first scan; press play.
Every setting is in the menu bar's menus; the panels sit in a fixed layout, in phi-SLAM's theme: "InLiER" (descriptor images, closures, each query's score against the threshold), "Uplink" (message sizes, field by field) and "GeLiFiSH" on the left, "MSA window" (the last window as a strip, the keyframes' totals and the last 1 km of their gaps against the bounds) and "Runtime and memory" (time per component against the scan period, per-scan history, memory held and resident over the run) along the bottom; "Layout" sizes them and the font, and a figure without room says so.
A live driver (e.g. Tok2Me's robot with live odometry) feeds `inlierpp.viz.Viewer.on_update` one scan at a time instead, with the payloads it sends (`payloads=up.messages(pl, closures)`) for the "Uplink" panel.

## ROS 2

`ros/` holds two ROS 2 (Jazzy) packages: `inlierpp_msgs` (the `Uplink` message) and `inlierpp_ros` (the node).
The repository goes in a workspace's `src/` as it is: colcon finds only these two (`modules/` carries `COLCON_IGNORE`).
Build them without the venv active, then run with the venv active, since the node imports `inlierpp` from it:

```bash
cd ~/ros2_ws && source /opt/ros/jazzy/setup.bash
colcon build --packages-select inlierpp_msgs inlierpp_ros && source install/setup.bash
source src/InLiERpp/.venv/bin/activate
ros2 launch inlierpp_ros inlierpp.launch.py config:=$PWD/src/InLiERpp/config/inlierpp.yaml robot:=a \
    cloud_topic:=/cloud_registered_body world_frame:=camera_init [rviz:=true] [use_sim_time:=true]
```

The node opens InLiERpp's live viewer by default (`inlierpp.viz`, as `python -m inlierpp.viz` draws a recorded run), on its own pipeline. `viewer:=false` runs it without, as on a robot. Without a display it runs without the viewer anyway, and closing the window leaves the node running. The viewer starts playing. Its pause holds the pipeline, so scans that arrive meanwhile are dropped (best-effort input) or queue (reliable, up to 10).

`rviz:=true` also opens RViz, with `ros/inlierpp_ros/rviz/inlierpp.rviz`.

- **Input**: a deskewed PointCloud2 in the sensor's frame, with its pose from TF (`world_frame` ← the cloud's frame at its stamp), as for GeLiFiSH's node. Examples are FAST-LIO's `/cloud_registered_body` with `camera_init`, or GLIM's deskewed points. A scan without a pose is skipped.
- **Settings**: the pipeline's settings come from InLiERpp's own YAML (`config`, plus `sensor` for its per-sensor overrides), not from ROS parameters. The node's own parameters (topic, frame, QoS) are in `ros/inlierpp_ros/config/inlierpp_ros.yaml`.
- **Robot name**: `inlierpp.robot` in the YAML, or the `robot` argument, names the robot. Its topics go under `<robot>/inlierpp/`, relative to the node's namespace. It is not part of the uplink or its key.

| topic | type | content |
|---|---|---|
| `<robot>/inlierpp/uplink` | `inlierpp_msgs/Uplink` | the stream ([PROTOCOL.md](PROTOCOL.md)), one `payload` per message, in order: the stream key (4 bytes, `u4`), then one keyframe message per new keyframe (never under 39 bytes, so a 4-byte message is always a key, and a restarted node starts a new stream). Reliable, transient local, keep all: a reader that starts late gets the whole stream. ROS adds 8 bytes per message (CDR header, array length) |
| `<robot>/inlierpp/keyframes` | `geometry_msgs/PoseArray` | every keyframe's pose so far |
| `<robot>/inlierpp/closures` | `visualization_msgs/MarkerArray` | the robot's loop closures so far, as lines between their keyframes |
| `<robot>/inlierpp/gelifish/scan` | `sensor_msgs/PointCloud2` | the preprocessed scan, `x y z ground moving`, in the input's frame |
| `<robot>/inlierpp/gelifish/keypoints` | `sensor_msgs/PointCloud2` | the persistent keypoints this scan observed, `x y z id logodds shape_ok`, in `world_frame` |
| `<robot>/inlierpp/gelifish/keypoints_global` | `sensor_msgs/PointCloud2` | every persistent keypoint so far, the same fields |
| `<robot>/inlierpp/gelifish/markers`, `.../markers_global` | `visualization_msgs/MarkerArray` | those keypoints' covariance ellipsoids (`marker_covariance`: `support` or `position`, at `marker_sigma` standard deviations), coloured by shape class as GeLiFiSH draws them: linear cyan, planar green, scatter orange |
| `<robot>/inlierpp/descriptor` | `sensor_msgs/Image` | each new keyframe's InLiER descriptor, its H histogram, R MINT row and A BEAM elevation stacked (rgb8), as the viewer draws them |

Every topic but the uplink has its own switch, `publish_<topic>` with `/` as `_` (e.g. `publish_gelifish_markers:=true`), in the params file or as a launch argument. `keyframes` and `closures` are on by default and latched. The rest are off, and each is built only while something subscribes to it. `markers_global` builds one marker per keypoint of the map every scan, in Python: on HeLiPR it roughly doubles the time per scan once the map holds a few thousand keypoints.

On SIGINT (Ctrl+C) or SIGTERM the node finishes at the next scan boundary: it builds the candidates still queued (`Pipeline.finish`), sends their keyframes, and waits up to 3 s for every reader to acknowledge the stream before it exits.
`ros/inlierpp_ros/test/replay_check.py` replays a HeLiPR stretch through the node, stops it, and checks its whole stream against the offline pipeline byte for byte (key, keyframe messages, and finish's).

## Tests

```bash
pip install -e ".[test]" && pytest tests
```
