"""inlierpp_ros: InLiER++ on a ROS 2 stream of registered scans, one robot.

Per PointCloud2 on ``cloud_topic`` (sensor frame, deskewed): its pose from TF (``world_frame`` <- the cloud's
frame at its stamp, waiting up to ``tf_timeout``; a scan without one is skipped), then ``Pipeline.update`` and
``Uplink.messages``.  It publishes under ``<robot>/inlierpp/``, relative to the node's namespace, where
``<robot>`` is the ``robot`` parameter, or else ``inlierpp.robot`` in ``config``:

* ``uplink`` (inlierpp_msgs/Uplink), always: the stream key (4 bytes), then one message per new keyframe, in
  order.  It is reliable, transient local and keeps them all, so a reader that starts late still gets the whole
  stream.

The rest each have a ``publish_<name>`` parameter (:data:`TOPICS`: name, topic, default).  Keyframes and closures
are latched; the others are built only while something subscribes to them:

* ``keyframes`` (geometry_msgs/PoseArray): every keyframe's pose so far, in ``world_frame``, after each new one;
* ``closures`` (visualization_msgs/MarkerArray): the robot's loop closures so far, as lines between their
  keyframes, after each new one;
* ``gelifish/scan`` (PointCloud2, the input's frame): the preprocessed scan, ``x y z ground moving``;
* ``gelifish/keypoints`` (PointCloud2, ``world_frame``): the persistent keypoints this scan observed, ``x y z id
  logodds shape_ok``; ``gelifish/keypoints_global``: every persistent keypoint so far, the same fields;
* ``gelifish/markers``, ``gelifish/markers_global`` (MarkerArray): those keypoints' ellipsoids, ``marker_covariance``
  (support or position) at ``marker_sigma`` standard deviations, coloured by shape class as GeLiFiSH's node and
  viewer draw them: linear cyan, planar green, scatter orange;
* ``descriptor`` (Image, rgb8): each new keyframe's InLiER descriptor, its H histogram, R MINT row and A BEAM
  elevation stacked, as the viewer draws them.

With ``viewer`` (the default) it also opens InLiERpp's live viewer (:class:`inlierpp.viz.Viewer`, as
``python -m inlierpp.viz`` draws a recorded run) on the node's own pipeline; without a display it runs on without
it, and closing the window leaves the node running.  The viewer starts playing; its pause holds the pipeline, and
the scans that come meanwhile are dropped (best-effort input) or queue (reliable, up to 10).

On SIGINT (Ctrl+C) or SIGTERM it finishes: at the next scan boundary it builds the candidates still queued
(``Pipeline.finish``), sends their keyframes, and waits up to :data:`ACK_WAIT` for the readers to have the stream.
"""
from __future__ import annotations

import array
import os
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
from inlier.viz.descriptors import describe
# shortcut: InLiER's private colour maps and upsampling, as inlierpp.viz uses them; drop them once InLiER exposes
# descriptor images
from inlier.viz.live import _INFERNO, _VIRIDIS, MINT_ROWS, PANEL_WIDTH_PX, _blocks, _image_u8
from sensor_msgs.msg import Image, PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import create_cloud, dtype_from_fields, read_points_numpy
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

#: the optional topics: parameter publish_<name> -> (topic under <robot>/inlierpp/, type, QoS, default)
TOPICS = {
    "keyframes": ("keyframes", PoseArray, LATEST, True),
    "closures": ("closures", MarkerArray, LATEST, True),
    "gelifish_scan": ("gelifish/scan", PointCloud2, 5, False),
    "gelifish_keypoints": ("gelifish/keypoints", PointCloud2, 5, False),
    "gelifish_keypoints_global": ("gelifish/keypoints_global", PointCloud2, 5, False),
    "gelifish_markers": ("gelifish/markers", MarkerArray, 5, False),
    # shortcut: one Marker object per keypoint of the map, built in Python every scan; throttle it for long runs
    "gelifish_markers_global": ("gelifish/markers_global", MarkerArray, 5, False),
    "descriptor": ("descriptor", Image, 5, False),
}
#: s without a scan after which the viewer draws a frame on its own, so its window answers
IDLE = 0.05
#: GeLiFiSH's shape-class colours (its node's shape_color): linear, planar, scatter
SHAPE_RGB = np.array([[0.20, 0.85, 0.95], [0.35, 0.90, 0.40], [0.95, 0.60, 0.20]])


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


#: PointField datatype of each column type the clouds below use
FIELD = {np.dtype(np.float32): PointField.FLOAT32, np.dtype(np.uint8): PointField.UINT8,
         np.dtype(np.uint32): PointField.UINT32}


def cloud(header, **columns: np.ndarray) -> PointCloud2:
    """A PointCloud2 of named columns of one length (float32, uint8 or uint32), packed in the order given."""
    fields, offset = [], 0
    for name, v in columns.items():
        fields.append(PointField(name=name, offset=offset, datatype=FIELD[v.dtype], count=1))
        offset += v.dtype.itemsize
    a = np.empty(len(next(iter(columns.values()))), dtype=dtype_from_fields(fields, offset))
    for name, v in columns.items():
        a[name] = v
    return create_cloud(header, fields, a)


def descriptor_image(token_id: np.ndarray, N_h: int, N_r: int, N_s: int, N_a: int) -> np.ndarray:
    """A descriptor's H, R and A images (InLiER's ``LiveViewer._panels``) stacked, ``(H, W, 3)`` uint8 RGB."""
    d = describe(token_id, N_h, N_r, N_s, N_a)
    panels = [_blocks(_image_u8(v, lut, span), max(1, PANEL_WIDTH_PX // max(1, v.shape[1])))
              for v, lut, span in ((d.full, _VIRIDIS, None), (np.tile(d.compact[None, :], (MINT_ROWS, 1)), _VIRIDIS, None),
                                   (d.beam_popcount, _INFERNO, (0.0, float(max(N_h, 1)))))]
    W = max(im.shape[1] for im in panels)
    rows = []
    for im in panels:
        rows += [np.pad(im, ((0, 0), (0, W - im.shape[1]), (0, 0))), np.zeros((4, W, 3), np.uint8)]
    return np.concatenate(rows[:-1])


def ellipsoids(header, p: np.ndarray, S: np.ndarray, Sigma_shape: np.ndarray, shape_ok: np.ndarray,
               k: float) -> MarkerArray:
    """Keypoints ``p`` as SPHERE markers shaped as their covariances ``S`` at ``k`` standard deviations, coloured
    by shape class, after a DELETEALL of the last message's (GeLiFiSH's node's ``markers``)."""
    out = [Marker(header=header, action=Marker.DELETEALL)]
    if not len(p):
        return MarkerArray(markers=out)
    l, V = np.linalg.eigh(S)
    V[np.linalg.det(V) < 0, :, 0] *= -1                 # a rotation, not a reflection
    q = Rotation.from_matrix(V).as_quat()
    scale = 2.0 * k * np.sqrt(np.maximum(l, 1e-12))
    # an untrusted neighbourhood is scatter; then linearity (l2 - l1) / l2 > 0.6, then planarity (l1 - l0) / l2 > 0.5
    e = np.linalg.eigvalsh(Sigma_shape)
    top = np.where(e[:, 2] > 1e-12, e[:, 2], np.inf)
    cls = np.where(~shape_ok.astype(bool) | ~np.isfinite(top), 2,
                   np.where((e[:, 2] - e[:, 1]) / top > 0.6, 0, np.where((e[:, 1] - e[:, 0]) / top > 0.5, 1, 2)))
    for i in range(len(p)):
        m = Marker(header=header, ns="keypoints", id=i, type=Marker.SPHERE, action=Marker.ADD)
        m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, p[i])
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = map(float, q[i])
        m.scale.x, m.scale.y, m.scale.z = map(float, scale[i])
        m.color.r, m.color.g, m.color.b = map(float, SHAPE_RGB[cls[i]])
        m.color.a = 0.6
        out.append(m)
    return MarkerArray(markers=out)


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
        reliable, log_period, viewer = p("input_reliable", False), p("log_period", 5.0), p("viewer", True)
        self.marker_sigma, marker_cov = p("marker_sigma", 2.0), p("marker_covariance", "support")
        if marker_cov not in ("support", "position"):
            raise ValueError(f"marker_covariance {marker_cov!r}: support or position")
        self.marker_cov = "Sigma_support" if marker_cov == "support" else "Sigma_pos"
        cfg = inlierpp.load(config or None, sensor or None)
        if robot:
            if not ROBOT.fullmatch(robot):
                raise ValueError(f"robot {robot!r} is not a ROS name: letters, digits and _, each part starting "
                                 f"with a letter, parts joined by /")
            cfg.inlierpp.robot = robot
        self.pl, self.up = inlierpp.Pipeline(cfg), inlierpp.Uplink(cfg)

        ns = "/".join(filter(None, (cfg.inlierpp.robot, "inlierpp")))
        self.uplink_pub = self.create_publisher(UplinkMsg, f"{ns}/uplink", STREAM)
        self.pubs = {name: self.create_publisher(kind, f"{ns}/{topic}", qos)
                     for name, (topic, kind, qos, default) in TOPICS.items() if p(f"publish_{name}", default)}
        ic = cfg.inlierpp.inlier.inlier
        self.grid = (ic.N_h, ic.N_r, ic.N_s, ic.N_a)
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
        self.sizes = []                                 # bytes of each keyframe message since the last status line
        self.busy = 0.0
        self.uplink_pub.publish(UplinkMsg(payload=struct.pack("<I", self.up.key)))   # the stream's first element
        self.viewer, self.drawn = None, 0.0             # the live viewer, and when it last drew
        if viewer and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            self.get_logger().warn("viewer: no display (DISPLAY, WAYLAND_DISPLAY), running without it")
        elif viewer:
            try:
                from inlierpp.viz import Viewer         # pyridescence, only for the viewer
                self.viewer = Viewer(self.pl, title=f"inlierpp -- {cfg.inlierpp.robot or 'robot'}")
                self.viewer.play()
            except Exception as e:                      # noqa: BLE001 -- the stream must not depend on the window
                self.get_logger().warn(f"viewer: {e!r}, running without it")
        self.get_logger().info(f"{cloud_topic} -> {self.get_namespace().rstrip('/')}/{ns}/"
                               f"{{{','.join(['uplink'] + [TOPICS[n][0] for n in self.pubs])}}}"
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
        T, stamp = pose_of(tf), stamp_of(msg.header.stamp)
        closures = self.pl.update(P, T, stamp)
        self.stamp = msg.header.stamp
        self.updates += 1
        payloads = self.publish(closures)
        if any(n.startswith("gelifish_") for n in self.pubs):
            self.publish_gelifish(msg.header)
        self.busy += time.perf_counter() - t0
        if self.viewer is not None:                     # last, and not timed: it renders, and holds while paused
            self.drawn = time.perf_counter()
            if not self.viewer.on_update(stamp, T, closures, payloads=payloads):
                self.viewer_closed()

    def want(self, name: str) -> bool:
        """Whether optional topic ``name`` is on and someone listens."""
        pub = self.pubs.get(name)
        return pub is not None and pub.get_subscription_count() > 0

    def publish(self, closures) -> list:
        """The uplink messages of what the pipeline just built and closed, sent, and the latched topics; the
        messages."""
        payloads = self.up.messages(self.pl, closures)
        for q, payload in zip(self.pl.queries, payloads):
            self.uplink_pub.publish(UplinkMsg(payload=payload))
            self.sent += len(payload)
            self.sizes.append(len(payload))
            self.poses.append(pose_msg(self.pl.T_ws[q.k]))
            tokens = self.pl.keyframes[q.k][1].token_id
            if self.want("descriptor") and len(tokens):
                im = descriptor_image(np.asarray(tokens), *self.grid)
                m = Image(height=im.shape[0], width=im.shape[1], encoding="rgb8", step=3 * im.shape[1],
                          data=array.array("B", im.tobytes()))
                m.header.stamp, m.header.frame_id = self.stamp, self.world
                self.pubs["descriptor"].publish(m)
        for c in closures:
            self.lines += [Point(x=float(v[0]), y=float(v[1]), z=float(v[2]))
                           for v in (self.pl.T_ws[c.query][:3, 3], self.pl.T_ws[c.match][:3, 3])]
        if payloads and "keyframes" in self.pubs:
            pa = PoseArray(poses=self.poses)
            pa.header.stamp, pa.header.frame_id = self.stamp, self.world
            self.pubs["keyframes"].publish(pa)
        if closures and "closures" in self.pubs:
            mk = Marker(ns="closures", id=0, type=Marker.LINE_LIST, action=Marker.ADD, points=self.lines)
            mk.header.stamp, mk.header.frame_id = self.stamp, self.world
            mk.pose.orientation.w, mk.scale.x = 1.0, 0.3
            mk.color.g, mk.color.a = 1.0, 1.0
            self.pubs["closures"].publish(MarkerArray(markers=[mk]))
        return payloads

    def idle(self) -> None:
        """A frame of the viewer once no scan has come for :data:`IDLE`, so its window answers."""
        if self.viewer is not None and time.perf_counter() - self.drawn > IDLE:
            self.drawn = time.perf_counter()
            if not self.viewer.spin():
                self.viewer_closed()

    def viewer_closed(self) -> None:
        self.viewer = None
        self.get_logger().info("viewer closed; running on without it")

    def publish_gelifish(self, header) -> None:
        """GeLiFiSH's last scan, its keypoints and its map, as clouds and ellipsoids, each if on and subscribed."""
        gf, k = self.pl.gf, self.pl.report.scan_index
        if self.want("gelifish_scan"):
            S = np.asarray(gf.scan, dtype=np.float32)
            self.pubs["gelifish_scan"].publish(cloud(header, x=S[:, 0], y=S[:, 1], z=S[:, 2],
                                                     ground=np.asarray(gf.ground_labels(), dtype=np.uint8),
                                                     moving=np.asarray(gf.moving_labels(), dtype=np.uint8)))
        world = type(header)(stamp=header.stamp, frame_id=self.world)
        for points, markers, since in (("gelifish_keypoints", "gelifish_markers", k),
                                       ("gelifish_keypoints_global", "gelifish_markers_global", None)):
            want_points, want_markers = self.want(points), self.want(markers)
            if not (want_points or want_markers):
                continue
            kw = gf.keypoints_world(since=since)
            keep = kw.last_scan == k if since is not None else np.ones(len(kw.ids), dtype=bool)
            p = kw.p[keep]
            if want_points:
                f = p.astype(np.float32)
                self.pubs[points].publish(cloud(world, x=f[:, 0], y=f[:, 1], z=f[:, 2],
                                                id=kw.ids[keep].astype(np.uint32),
                                                logodds=kw.logodds[keep].astype(np.float32),
                                                shape_ok=kw.shape_ok[keep].astype(np.uint8)))
            if want_markers:
                self.pubs[markers].publish(ellipsoids(world, p, getattr(kw, self.marker_cov)[keep],
                                                      kw.Sigma_shape[keep], kw.shape_ok[keep], self.marker_sigma))

    def log(self) -> None:
        """A status line: counts, the uplink's total and mean, and the size of each message since the last line."""
        n, new, self.sizes = len(self.poses), self.sizes, []
        self.get_logger().info(f"{self.scans} scans ({self.skipped} skipped), {len(self.pl.keyframes)} keyframes, "
                               f"{len(self.lines) // 2} closures, uplink {self.sent / 1e3:.1f} kB in {n} messages "
                               f"({self.sent / max(n, 1):.0f} B mean), new: {'... ' * (len(new) > 30)}"
                               f"{' '.join(map(str, new[-30:])) + ' B' if new else 'none'}; "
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
    node = None

    def on_signal(*_) -> None:                         # acted on between scans, never inside one; repeats are no-ops
        stop.set()
        if getattr(node, "viewer", None) is not None:
            node.viewer.play()                          # out of a pause, which would hold the scan forever

    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, on_signal)
    try:
        node = InlierppNode()
        ex = SingleThreadedExecutor()
        ex.add_node(node)
        while not stop.is_set() and rclpy.ok():
            ex.spin_once(timeout_sec=IDLE if node.viewer is not None else 0.1)
            node.idle()
        node.finish()
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
