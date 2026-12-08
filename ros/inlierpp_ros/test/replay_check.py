"""Replays a HeLiPR stretch (FAST-LIO poses, <seq>/fast_lio/<Sensor>_poses.npy) through inlierpp_node, as clouds
and TF, stops it with SIGINT, and checks its uplink stream byte for byte: the 4-byte key first, then every
keyframe message, the ones its finish sent included.  The node runs with every optional topic on and subscribed,
so they are checked to arrive (GeLiFiSH's one per scan, a descriptor per keyframe) and shown not to change the
stream.  With the workspace sourced and the venv active:

    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 replay_check.py \\
        <helipr>/Town1/Deskewed_LiDAR/Aeva 14800 15260 <config/inlierpp.yaml> Aeva a [rate_hz, 5]

It starts the node itself, so both run on the same thread count (InLiER's verify sums over its threads).
Reference 1: the pipeline fed exactly what the node decodes (points_of / pose_of / stamp_of of the published
messages), finished: must equal the node's stream.  Reference 2: the pipeline fed the raw sequence (xyzi float32,
the float64 pose, the float stamp): reported, to see whether the ROS round trip itself changes anything.
No other node may publish <robot>/inlierpp/uplink meanwhile.
"""
import signal
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import TransformStamped
from gelifish.io import Sequence
from inlierpp_msgs.msg import Uplink as UplinkMsg
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import MarkerArray

import inlierpp
from inlierpp_ros.node import STREAM, points_of, pose_of, stamp_of

seq_dir, lo, hi, config, sensor, robot = sys.argv[1:7]
lo, hi = int(lo), int(hi)
rate = float(sys.argv[7]) if len(sys.argv) > 7 else 5.0
WORLD, FRAME, TOPIC = "camera_init", "lidar", "/replay/points"

seq = Sequence(seq_dir)
T = np.load(Path(seq_dir).parents[1] / "fast_lio" / f"{Path(seq_dir).name}_poses.npy")
seq.poses = np.linalg.inv(T[lo]) @ T
cfg = inlierpp.load(config, sensor)

msgs, ref, raw = [], [], []
pl1, up1, pl2, up2 = inlierpp.Pipeline(cfg), inlierpp.Uplink(cfg), inlierpp.Pipeline(cfg), inlierpp.Uplink(cfg)
t0 = time.time()
for k, P, Tk, stamp, _ in seq.frames(lo, hi + 1):
    if len(P) < 3:
        continue
    sec = int(np.floor(stamp))
    st = TimeMsg(sec=sec, nanosec=min(int(round((stamp - sec) * 1e9)), 999_999_999))
    tf = TransformStamped()
    tf.header.stamp, tf.header.frame_id, tf.child_frame_id = st, WORLD, FRAME
    q = Rotation.from_matrix(Tk[:3, :3]).as_quat()
    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, Tk[:3, 3])
    tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = map(float, q)
    cloud = create_cloud_xyz32(Header(stamp=st, frame_id=FRAME), P[:, :3])
    msgs.append((tf, cloud))
    ref += up1.messages(pl1, pl1.update(points_of(cloud), pose_of(tf), stamp_of(st)))
    raw += up2.messages(pl2, pl2.update(P, Tk, stamp))
n_updates = len(ref)
ref += up1.messages(pl1, pl1.finish())
raw += up2.messages(pl2, pl2.finish())
key = struct.pack("<I", up1.key)
print(f"references: {len(msgs)} scans, {len(ref)} keyframe messages ({len(ref) - n_updates} from finish, "
      f"{sum(map(len, ref))} B), {time.time() - t0:.0f} s; ROS round trip vs raw sequence: "
      f"{'identical' if ref == raw else 'DIFFERENT'}", flush=True)

#: the per-scan optional topics and their types (descriptor: one per keyframe)
VIZ = {"gelifish/scan": PointCloud2, "gelifish/keypoints": PointCloud2, "gelifish/keypoints_global": PointCloud2,
       "gelifish/markers": MarkerArray, "gelifish/markers_global": MarkerArray, "descriptor": Image}
exe = Path(get_package_prefix("inlierpp_ros")) / "lib" / "inlierpp_ros" / "inlierpp_node"
proc = subprocess.Popen([str(exe), "--ros-args", "-r", "__node:=inlierpp_replay_check", "-p", f"cloud_topic:={TOPIC}", "-p", f"world_frame:={WORLD}",
                         "-p", "input_reliable:=true", "-p", "tf_timeout:=0.5", "-p", f"robot:={robot}",
                         "-p", f"config:={config}", "-p", f"sensor:={sensor}", "-p", "log_period:=0.0", "-p", "viewer:=false",
                         *[a for t in VIZ for a in ("-p", f"publish_{t.replace('/', '_')}:=true")]])
rclpy.init()
node = Node("replay_check")
tfb = TransformBroadcaster(node)
pub = node.create_publisher(type(msgs[0][1]), TOPIC, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
got = []
node.create_subscription(UplinkMsg, f"/{robot}/inlierpp/uplink", lambda m: got.append(bytes(m.payload)), STREAM)
seen = {t: [] for t in VIZ}
for t, kind in VIZ.items():
    size = (lambda m: len(m.markers)) if kind is MarkerArray else (lambda m: m.width * m.height)
    node.create_subscription(kind, f"/{robot}/inlierpp/{t}", lambda m, t=t, size=size: seen[t].append(size(m)),
                             QoSProfile(depth=50))
ex = SingleThreadedExecutor()
ex.add_node(node)
th = threading.Thread(target=ex.spin)
th.start()
while pub.get_subscription_count() == 0 or not got:     # the node is up once its key has arrived
    time.sleep(0.2)
for tf, cloud in msgs:
    tfb.sendTransform(tf)
    time.sleep(0.01)
    pub.publish(cloud)
    time.sleep(1.0 / rate)
deadline = time.time() + 60
while len(got) < 1 + n_updates and time.time() < deadline:   # the node catches up with the last scans
    time.sleep(0.5)
proc.send_signal(signal.SIGINT)
code = proc.wait(timeout=60)
time.sleep(1.0)                                          # acked before the node exited; let the callbacks run
ex.shutdown()
th.join()
node.destroy_node()
rclpy.shutdown()

stream = got[1:]
print(f"node: exit {code}; first message {got[0].hex() if got else None} (key {key.hex()}); "
      f"{len(stream)} keyframe messages ({len(stream) - n_updates} after SIGINT, {sum(map(len, stream))} B)")
print("viz: " + ", ".join(f"{t} {len(v)} msgs (last {v[-1] if v else 0} px/points/markers)" for t, v in seen.items()))
viz_ok = all(len(seen[t]) == len(msgs) for t in VIZ if t != "descriptor") and len(seen["descriptor"]) == len(ref)
same = got[:1] == [key] and stream == ref and code == 0 and viz_ok
if stream != ref:
    bad = next((i for i, (a, b) in enumerate(zip(stream, ref)) if a != b), min(len(stream), len(ref)))
    print(f"first difference at keyframe message {bad}")
print("IDENTICAL" if same else "MISMATCH")
sys.exit(0 if same else 1)
