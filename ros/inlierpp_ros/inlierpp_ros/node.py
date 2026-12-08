"""inlierpp_ros: InLiER++ on a ROS 2 stream of registered scans, one robot.

Per PointCloud2 on ``cloud_topic`` (sensor frame, deskewed): its pose from TF (``world_frame`` <- the cloud's
frame at its stamp, waiting up to ``tf_timeout``; a scan without one is skipped), then ``Pipeline.update`` and
``Uplink.messages``.  It publishes under ``<robot>/inlierpp/``, relative to the node's namespace, where
``<robot>`` is the ``robot`` parameter, or else ``inlierpp.robot`` in ``config``:

* ``uplink`` (inlierpp_msgs/Uplink): the stream key (4 bytes), then one message per new keyframe, in order.  It
  is reliable, transient local and keeps them all, so a reader that starts late still gets the whole stream;
* ``keyframes`` (geometry_msgs/PoseArray): every keyframe's pose so far, in ``world_frame``, after each new one;
* ``closures`` (visualization_msgs/MarkerArray): the robot's loop closures so far, as lines between their
  keyframes, after each new one.

On SIGINT (Ctrl+C) or SIGTERM it finishes: at the next scan boundary it builds the candidates still queued
(``Pipeline.finish``), sends their keyframes, and waits up to :data:`ACK_WAIT` for the readers to have the stream.
"""
from __future__ import annotations

import signal
import struct
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose, PoseArray, Quaternion
from inlierpp_msgs.msg import Uplink as UplinkMsg
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import read_points_numpy
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

import inlierpp
from inlierpp.config import ROBOT

#: the uplink stream: every message, in order, kept for a reader that joins late.
#: shortcut: keeps the run's payloads in the publisher (~0.6 MB for a 24k-scan HeLiPR session); bound it for days-long runs
STREAM = QoSProfile(depth=1, history=HistoryPolicy.KEEP_ALL, reliability=ReliabilityPolicy.RELIABLE,
                    durability=DurabilityPolicy.TRANSIENT_LOCAL)
#: s, at the end, for the readers to acknowledge the stream (ros2 launch escalates SIGINT to SIGTERM after 5 s,
#: to SIGKILL after 10 s)
ACK_WAIT = 3.0
#: keyframes and closures: the latest for a viewer that joins late
LATEST = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def points_of(msg: PointCloud2) -> np.ndarray:
    """The cloud's finite points, ``(N, 3)`` x y z."""
    return read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)


def pose_of(tf) -> np.ndarray:
    """A geometry_msgs/TransformStamped as a 4x4 pose."""
    t, q = tf.transform.translation, tf.transform.rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = t.x, t.y, t.z
    return T


def stamp_of(stamp) -> float:
    """A builtin_interfaces/Time in seconds."""
    return stamp.sec + stamp.nanosec * 1e-9


def pose_msg(T: np.ndarray) -> Pose:
    x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
    return Pose(position=Point(x=float(T[0, 3]), y=float(T[1, 3]), z=float(T[2, 3])),
                orientation=Quaternion(x=float(x), y=float(y), z=float(z), w=float(w)))


class InlierppNode(Node):
    def __init__(self) -> None:
        super().__init__("inlierpp")
        p = lambda name, default: self.declare_parameter(name, default).value   # noqa: E731
        config, sensor, robot = p("config", ""), p("sensor", ""), p("robot", "")
        cloud_topic, self.world = p("cloud_topic", "/cloud_registered_body"), p("world_frame", "camera_init")
        self.timeout = Duration(seconds=p("tf_timeout", 0.1))
        reliable, log_period = p("input_reliable", False), p("log_period", 5.0)
        cfg = inlierpp.load(config or None, sensor or None)
        if robot:
            if not ROBOT.fullmatch(robot):
                raise ValueError(f"robot {robot!r} is not a ROS name: letters, digits and _, each part starting "
                                 f"with a letter, parts joined by /")
            cfg.inlierpp.robot = robot
        self.pl, self.up = inlierpp.Pipeline(cfg), inlierpp.Uplink(cfg)

        ns = "/".join(filter(None, (cfg.inlierpp.robot, "inlierpp")))
        self.uplink_pub = self.create_publisher(UplinkMsg, f"{ns}/uplink", STREAM)
        self.kf_pub = self.create_publisher(PoseArray, f"{ns}/keyframes", LATEST)
        self.closure_pub = self.create_publisher(MarkerArray, f"{ns}/closures", LATEST)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self, spin_thread=True)   # lookups wait while a scan runs
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE) if reliable else qos_profile_sensor_data
        self.create_subscription(PointCloud2, cloud_topic, self.on_cloud, qos)
        if log_period > 0:
            self.create_timer(log_period, self.log)

        self.stamp = None                               # the last scan's header stamp
        self.poses = []                                 # keyframes' Pose messages, in order (their poses never change)
        self.lines = []                                 # closures' end points, two Points each
        self.scans = self.skipped = self.sent = self.updates = 0
        self.busy = 0.0
        self.uplink_pub.publish(UplinkMsg(payload=struct.pack("<I", self.up.key)))   # the stream's first element
        self.get_logger().info(f"{cloud_topic} -> {self.get_namespace().rstrip('/')}/{ns}/{{uplink,keyframes,closures}}"
                               f", poses from TF {self.world}; config {config or 'defaults'}"
                               f"{f' (sensor {sensor})' if sensor else ''}, stream key {self.up.key:08x}")

    def on_cloud(self, msg: PointCloud2) -> None:
        self.scans += 1
        try:
            tf = self.tf.lookup_transform(self.world, msg.header.frame_id, Time.from_msg(msg.header.stamp),
                                          self.timeout)
        except TransformException as e:
            self.skipped += 1
            self.get_logger().warn(f"scan skipped, no pose: {e}", throttle_duration_sec=5.0)
            return
        P = points_of(msg)
        if len(P) < 3:
            self.skipped += 1
            return
        t0 = time.perf_counter()
        closures = self.pl.update(P, pose_of(tf), stamp_of(msg.header.stamp))
        self.stamp = msg.header.stamp
        self.updates += 1
        self.publish(closures)
        self.busy += time.perf_counter() - t0

    def publish(self, closures) -> None:
        payloads = self.up.messages(self.pl, closures)
        for q, payload in zip(self.pl.queries, payloads):
            self.uplink_pub.publish(UplinkMsg(payload=payload))
            self.sent += len(payload)
            self.poses.append(pose_msg(self.pl.T_ws[q.k]))
        if payloads:
            pa = PoseArray(poses=self.poses)
            pa.header.stamp, pa.header.frame_id = self.stamp, self.world
            self.kf_pub.publish(pa)
        if closures:
            for c in closures:
                self.lines += [Point(x=float(v[0]), y=float(v[1]), z=float(v[2]))
                               for v in (self.pl.T_ws[c.query][:3, 3], self.pl.T_ws[c.match][:3, 3])]
            mk = Marker(ns="closures", id=0, type=Marker.LINE_LIST, action=Marker.ADD, points=self.lines)
            mk.header.stamp, mk.header.frame_id = self.stamp, self.world
            mk.pose.orientation.w, mk.scale.x = 1.0, 0.3
            mk.color.g, mk.color.a = 1.0, 1.0
            self.closure_pub.publish(MarkerArray(markers=[mk]))

    def log(self) -> None:
        self.get_logger().info(f"{self.scans} scans ({self.skipped} skipped), {len(self.pl.keyframes)} keyframes, "
                               f"{len(self.lines) // 2} closures, uplink {self.sent / 1e3:.1f} kB; "
                               f"{1e3 * self.busy / max(self.updates, 1):.1f} ms a scan")

    def finish(self) -> None:
        """The candidates still queued, built and sent; then up to :data:`ACK_WAIT` for the readers' acks."""
        n = len(self.pl.keyframes)
        self.publish(self.pl.finish())
        acked = self.uplink_pub.wait_for_all_acked(Duration(seconds=ACK_WAIT))
        self.log()
        self.get_logger().info(f"finished: {len(self.pl.keyframes) - n} more keyframes sent, "
                               + ("every reader has the stream" if acked else f"not acknowledged after {ACK_WAIT} s"))


def main(argv=None) -> None:
    # rclpy's own handler would shut the context down on SIGINT, before anything more could be sent
    rclpy.init(args=argv, signal_handler_options=SignalHandlerOptions.NO)
    stop = threading.Event()
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.set())        # acted on between scans, never inside one; repeats are no-ops
    node = None
    try:
        node = InlierppNode()
        ex = SingleThreadedExecutor()
        ex.add_node(node)
        while not stop.is_set() and rclpy.ok():
            ex.spin_once(timeout_sec=0.1)
        node.finish()
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
