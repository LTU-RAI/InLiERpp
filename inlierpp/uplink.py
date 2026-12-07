"""What a robot sends the server: one ``bytes`` payload per keyframe, after a stream header.

``PROTOCOL.md`` is the spec.  A robot's stream starts with :func:`header` (protocol version,
``uplink`` mode, a hash of the InLiER token layout), then one :class:`Message` per new keyframe,
in order: its id, pose and ground plane, its tokens sorted and deflated (:func:`encode`), each
keypoint's place in its token's bin in ``uplink.residual_bits`` bits per axis (:func:`residuals`),
and the robot's own closures from it.  Under ``uplink.incremental`` each track goes on the link
once, with the first keyframe holding it (:class:`Link`): the stream then needs ordered delivery.
A message is the layout stage1 counted (its ``Message.nbytes``), except that an empty tokens or
flips field is an empty deflate stream (2 bytes) instead of nothing, so every field can be found.

:class:`Uplink` is the robot's side; :func:`parse` reads a payload back into its fields.
"""
from __future__ import annotations

import math
import struct
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from inlier import InLiER_Config, unpack_token_ids
from scipy.spatial.transform import Rotation

__all__ = ["VERSION", "POSE", "PLANE", "Header", "Link", "Message", "Uplink",
           "decode", "encode", "header", "layout_hash", "leb128", "pack_residuals", "parse", "parse_header",
           "pose_bytes", "residuals", "unleb128"]

#: protocol version, the header's first byte
VERSION = 1
#: bytes of a pose: its rotation vector and translation, 6 little-endian float32 (:func:`pose_bytes`)
POSE = 24
#: bytes of a ground plane: GS's ``(gz, gx, gy)``, 3 little-endian float32
PLANE = 12


def leb128(values: Sequence[int]) -> bytes:
    """Non-negative ints as LEB128 varints: 7 bits a byte, the low ones first."""
    out = bytearray()
    for v in values:
        while v >= 0x80:
            out.append(v & 0x7F | 0x80)
            v >>= 7
        out.append(v)
    return bytes(out)


def unleb128(data: bytes) -> List[int]:
    """:func:`leb128`'s ints back."""
    out, v, shift = [], 0, 0
    for byte in data:
        v |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            out.append(v)
            v = shift = 0
    return out


def encode(token_id: np.ndarray) -> bytes:
    """Token ids on the wire: sorted (their order carries nothing), the gaps as LEB128 varints,
    raw deflate (level 9, no zlib header)."""
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    gaps = leb128(np.diff(np.sort(np.asarray(token_id, dtype=np.int64)), prepend=0).tolist())
    return c.compress(gaps) + c.flush()


def decode(wire: bytes) -> np.ndarray:
    """:func:`encode`'s token ids back, sorted."""
    ids = np.cumsum(unleb128(zlib.decompress(wire, -15)), dtype=np.int64)
    return ids.astype(np.uint64 if ids.max(initial=0) > np.iinfo(np.uint32).max else np.uint32)


def pose_bytes(T: np.ndarray) -> bytes:
    """A pose on the wire: its rotation vector and translation, little-endian float32, :data:`POSE` bytes."""
    T = np.asarray(T, dtype=np.float64)
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]].astype("<f4").tobytes()


def _bins(token_id: np.ndarray, cfg: InLiER_Config) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """Each token's bin centre in the ground-aligned frame -- ``(range, azimuth, height)`` -- and
    the bins' widths."""
    Nh, Nr = int(cfg.N_h), int(cfg.N_r)
    Ns, Na = int(max(1, cfg.N_s)), int(max(1, cfg.N_a))
    hb, rb, _, ab = unpack_token_ids(token_id, Nr, Ns, Na)
    z_edges = np.linspace(cfg.z_min, cfg.z_max, Nh + 1)
    rw = float(min(cfg.r_max, cfg.xy_max)) / Nr
    aw = 2 * math.pi / Na
    # InLiER's azimuth bins sit on the cardinals
    return ((rb + 0.5) * rw, ab * aw - math.pi, (z_edges[hb] + z_edges[hb + 1]) / 2,
            (rw, aw, float(z_edges[1] - z_edges[0])))


def residuals(p: np.ndarray, token_id: np.ndarray, T_ground: np.ndarray, cfg: InLiER_Config,
              bits: int) -> np.ndarray:
    """Keypoints ``p`` (sensor frame, one per token) as their places in their tokens' bins:
    ``(K, 3)`` range, azimuth and height codes of ``bits`` bits each, the bin cut in ``2^bits``
    equal steps (a keypoint outside its bin -- clipped in height -- takes the nearest step)."""
    rc, ac, zc, (rw, aw, zw) = _bins(token_id, cfg)
    T_ground = np.asarray(T_ground, dtype=np.float64)
    pa = np.asarray(p, dtype=np.float64) @ T_ground[:3, :3].T + T_ground[:3, 3]
    off = np.c_[np.hypot(pa[:, 0], pa[:, 1]) - rc,
                (np.arctan2(pa[:, 1], pa[:, 0]) - ac + math.pi) % (2 * math.pi) - math.pi,
                pa[:, 2] - zc] / np.array([rw, aw, zw])
    n = 1 << bits
    return np.clip(np.floor((off + 0.5) * n), 0, n - 1).astype(np.uint8)


def pack_residuals(codes: np.ndarray, bits: int) -> bytes:
    """:func:`residuals`' codes on the wire: ``bits`` bits each, MSB first, packed, no padding but the last byte's."""
    b = (codes.reshape(-1, 1) >> np.arange(bits - 1, -1, -1, dtype=np.uint8)) & 1
    return np.packbits(b.astype(np.uint8)).tobytes()


def layout_hash(cfg: InLiER_Config) -> int:
    """CRC-32 of the token layout a decoder needs: ``N_h N_r N_s N_a`` as little-endian uint16, then
    ``z_min z_max r_max xy_max`` as little-endian float64."""
    return zlib.crc32(struct.pack("<4H4d", int(cfg.N_h), int(cfg.N_r), int(cfg.N_s), int(cfg.N_a),
                                  float(cfg.z_min), float(cfg.z_max), float(cfg.r_max), float(cfg.xy_max)))


@dataclass
class Header:
    """A stream's first payload, :data:`VERSION` and the uplink mode the messages follow."""

    version: int
    residual_bits: int
    incremental: bool
    layout: int                         # :func:`layout_hash` of the robot's InLiER config

    def to_bytes(self) -> bytes:
        return struct.pack("<BBI", self.version, self.residual_bits | self.incremental << 4, self.layout)


def header(cfg) -> bytes:
    """The stream header of a robot running ``cfg`` (:class:`inlierpp.config.Config`): 6 bytes."""
    return Header(VERSION, cfg.uplink.residual_bits, cfg.uplink.incremental,
                  layout_hash(cfg.inlierpp.inlier.inlier)).to_bytes()


def parse_header(payload: bytes) -> Header:
    """:func:`header` back; a version other than :data:`VERSION` is an error."""
    version, mode, layout = struct.unpack("<BBI", payload)
    if version != VERSION:
        raise ValueError(f"uplink protocol version {version}; this reader is {VERSION}")
    return Header(version, mode & 0x0F, bool(mode & 0x10), layout)


@dataclass
class Message:
    """One keyframe's payload, field by field as on the wire."""

    k: int                              # its keyframe (scan index)
    pose: bytes                         # its given pose, sensor -> the robot's world, :func:`pose_bytes`
    plane: bytes                        # GS's plane of its scan, :data:`PLANE`
    tokens: bytes                       # :func:`encode` of its token ids (uplink.incremental: its new tracks')
    res: bytes = b""                    # their keypoints' places in their bins, :func:`pack_residuals`, in tokens' order
    base: Optional[int] = None          # uplink.incremental only: the link index of its first new track
    flips: bytes = b""                  # uplink.incremental only: the sent tracks joining or leaving it, link indices, :func:`encode`
    loops: List[Tuple[int, bytes]] = field(default_factory=list)   # the robot's closures from it: (match keyframe, pose)

    def to_bytes(self) -> bytes:
        out = [leb128([self.k]), self.pose, self.plane]
        if self.base is not None:
            out.append(leb128([self.base]))
        out += [self.tokens, self.res]
        if self.base is not None:
            out.append(self.flips)
        for j, T in self.loops:
            out += [leb128([j]), T]
        return b"".join(out)


def _uleb(buf: bytes, i: int) -> Tuple[int, int]:
    v = shift = 0
    while True:
        byte = buf[i]
        i += 1
        v |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return v, i


def _deflated(buf: bytes, i: int) -> Tuple[bytes, int]:
    d = zlib.decompressobj(-15)
    d.decompress(buf[i:])
    if not d.eof:
        raise ValueError("truncated deflate stream")
    end = len(buf) - len(d.unused_data)
    return buf[i:end], end


def parse(payload: bytes, residual_bits: int, incremental: bool) -> Message:
    """A keyframe payload back into its fields, for the stream's ``uplink`` mode."""
    k, i = _uleb(payload, 0)
    pose, plane = payload[i:i + POSE], payload[i + POSE:i + POSE + PLANE]
    i += POSE + PLANE
    base = None
    if incremental:
        base, i = _uleb(payload, i)
    tokens, i = _deflated(payload, i)
    n = (3 * len(decode(tokens)) * residual_bits + 7) // 8
    if i + n > len(payload):
        raise ValueError("truncated residuals")
    m = Message(k, pose, plane, tokens, payload[i:i + n], base)
    i += n
    if incremental:
        m.flips, i = _deflated(payload, i)
    while i < len(payload):
        j, i = _uleb(payload, i)
        if i + POSE > len(payload):
            raise ValueError("truncated closure")
        m.loops.append((j, payload[i:i + POSE]))
        i += POSE
    return m


class Link:
    """A robot's side of ``uplink.incremental``: which of its tracks the server has.  Each track goes
    on the link once, with the first keyframe holding it, numbered in the order sent (no track id
    crosses); a message says where its new tracks' numbers start (:attr:`Message.base`), so a lost
    one leaves only a gap.  After that a keyframe names only the sent tracks that joined or left it
    since the robot's last keyframe (:attr:`Message.flips`)."""

    def __init__(self) -> None:
        self.index: Dict[int, int] = {}                 # GeLiFiSH track id -> link index
        self.members = np.zeros(0, dtype=np.int64)      # the last keyframe's, link indices, sorted

    def take(self, ids: np.ndarray, token_id: np.ndarray) -> Tuple[np.ndarray, int, np.ndarray]:
        """A keyframe's tracks (GeLiFiSH ids) and their tokens: the positions of its new tracks,
        sorted by token as :func:`encode` sends them, the first one's link index, and the flips."""
        ids = ids.tolist()
        new = np.nonzero([i not in self.index for i in ids])[0]
        order = new[np.argsort(token_id[new].astype(np.int64), kind="stable")]
        n0 = len(self.index)
        for L, a in enumerate(order.tolist(), n0):
            self.index[ids[a]] = L
        members = np.sort(np.array([self.index[i] for i in ids], dtype=np.int64))
        flips = np.setdiff1d(np.setxor1d(self.members, members), np.arange(n0, len(self.index)))
        self.members = members
        return order, n0, flips


class Uplink:
    """One robot's side of the link: :meth:`header` once, then :meth:`messages` after every
    ``Pipeline.update`` / ``finish``."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.bits = cfg.uplink.residual_bits
        self.link = Link() if cfg.uplink.incremental else None

    def header(self) -> bytes:
        return header(self.cfg)

    def message(self, pl, j: int, loops: Sequence[Tuple[int, bytes]] = ()) -> Message:
        """Keyframe ``j`` of pipeline ``pl``, with the robot's closures from it."""
        kp, tok = pl.keyframes[j]
        t = np.asarray(tok.token_id)
        m = Message(j, pose_bytes(pl.T_ws[j]), np.asarray(pl.planes[j], dtype="<f4").tobytes(), b"", loops=list(loops))
        if self.link is None:
            order = np.argsort(t.astype(np.int64), kind="stable")
        else:
            order, m.base, flips = self.link.take(pl.ids[j], t)
            m.flips = encode(flips)
        m.tokens = encode(t[order])
        if self.bits and len(order):
            m.res = pack_residuals(residuals(np.asarray(kp.p)[order], t[order], kp.T_ground,
                                             pl.cfg.inlierpp.inlier.inlier, self.bits), self.bits)
        return m

    def messages(self, pl, closures: Sequence = ()) -> List[bytes]:
        """The payloads of the keyframes ``pl``'s last ``update`` / ``finish`` made, in order, each with
        the closures (of that call) from it."""
        loops = defaultdict(list)
        for c in closures:
            loops[c.query].append((c.match, pose_bytes(c.T)))
        return [self.message(pl, q.k, loops[q.k]).to_bytes() for q in pl.queries]
