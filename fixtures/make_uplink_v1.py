"""Writes the uplink v1 fixture (``PROTOCOL.md``): ``uplink_v1.npz`` and ``uplink_v1_hello.json`` here.

    python fixtures/make_uplink_v1.py <HeLiPR root>      # e.g. ~/data/inlierpp_data/helipr

One robot (Town1 Aeva, FAST-LIO poses, scans 14800-15260: 72 keyframes, 7 closures) at
``config/inlierpp.yaml``, its uplink at ``uplink.incremental`` and ``residual_bits`` 4.  The npz
holds, per keyframe, in message order:

* what the encoder took (``in_*``): keyframe id, pose, plane, ``T_ground``, GeLiFiSH track ids,
  keypoints and token ids, and the closures sent with it -- ``tests/test_uplink.py`` re-encodes
  them.  Keypoints and token ids are kept for the tracks new in that keyframe only, the rest are 0:
  the incremental encoder reads no others;
* the payloads (``inc``), concatenated, with offsets;
* the payloads decoded by this spec's rules (``dec_*``, incremental): pose and ``T_ground`` from
  the float32 fields, ``base``, the token ids and the keypoints rebuilt from bins and residuals in
  the keyframe's sensor frame (its new tracks, in ``tokens`` order), the keyframe's members after
  its flips (link indices), and its closures.  What a reader of the stream must reproduce.

Variable-length rows are concatenated, ``<name>_off`` (n + 1) giving where row ``i`` starts and ends.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from gelifish.io import Sequence
from inlier import align_ground, unpack_token_ids
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import inlierpp
from inlierpp.uplink import Uplink, decode, parse

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parent / "config" / "inlierpp.yaml"
SEQ, SENSOR, LO, HI = "Town1", "Aeva", 14800, 15260


def pose_of(b: bytes) -> np.ndarray:
    v = np.frombuffer(b, dtype="<f4").astype(np.float64)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_rotvec(v[:3]).as_matrix(), v[3:]
    return T


def keypoints(token_id, T_ground, cfg, codes, bits) -> np.ndarray:
    """Keypoints rebuilt from tokens and residual codes, sensor frame (PROTOCOL.md, Residuals)."""
    Nh, Nr, Ns, Na = int(cfg.N_h), int(cfg.N_r), int(max(1, cfg.N_s)), int(max(1, cfg.N_a))
    hb, rb, _, ab = unpack_token_ids(token_id, Nr, Ns, Na)
    z_edges = np.linspace(cfg.z_min, cfg.z_max, Nh + 1)
    rw, aw, zw = float(min(cfg.r_max, cfg.xy_max)) / Nr, 2 * math.pi / Na, float(z_edges[1] - z_edges[0])
    d = ((codes.astype(np.float64) + 0.5) / (1 << bits) - 0.5) * np.array([rw, aw, zw])
    r, a = (rb + 0.5) * rw + d[:, 0], ab * aw - math.pi + d[:, 1]
    z = (z_edges[hb] + z_edges[hb + 1]) / 2 + d[:, 2]
    pa = np.c_[r * np.cos(a), r * np.sin(a), z]
    return (pa - T_ground[:3, 3]) @ T_ground[:3, :3]


def cat(rows, dtype, width=None):
    rows = [np.asarray(r, dtype=dtype).reshape(-1, *(() if width is None else (width,))) for r in rows]
    off = np.cumsum([0] + [len(r) for r in rows])
    empty = np.zeros((0,) if width is None else (0, width), dtype=dtype)
    return np.concatenate(rows) if rows else empty, off


def main(root):
    seq_dir = Path(root).expanduser() / SEQ / "Deskewed_LiDAR" / SENSOR
    cfg = inlierpp.load(CONFIG, SENSOR)
    seq = Sequence(seq_dir)
    T = np.load(seq_dir.parents[1] / "fast_lio" / f"{SENSOR}_poses.npy")
    seq.poses = np.linalg.inv(T[LO]) @ T
    pl = inlierpp.Pipeline(cfg)
    inc = Uplink(cfg)
    inc.session = 0
    rec = {k: [] for k in ("k", "T_ws", "plane", "T_ground", "p", "tok", "ids", "loops", "inc", "all_p")}
    sent: set = set()

    def take(closures):
        for q, a in zip(pl.queries, inc.messages(pl, closures)):
            kp, tok = pl.keyframes[q.k]
            ids = pl.ids[q.k]
            new = np.array([i not in sent for i in ids.tolist()], dtype=bool)
            sent.update(ids.tolist())
            for key, v in (("k", q.k), ("T_ws", pl.T_ws[q.k]), ("plane", pl.planes[q.k]), ("T_ground", kp.T_ground),
                           ("p", np.where(new[:, None], kp.p, 0.0)), ("tok", np.where(new, tok.token_id, 0)),
                           ("ids", ids), ("loops", [(c.match, c.T) for c in closures if c.query == q.k]),
                           ("inc", a), ("all_p", kp.p)):
                rec[key].append(v)

    for _, P, T_ws, stamp, _ in seq.frames(LO, HI + 1):
        take(pl.update(P, T_ws, stamp))
    take(pl.finish())

    icfg, bits = cfg.inlierpp.inlier.inlier, cfg.uplink.residual_bits
    dec = {k: [] for k in ("pose", "T_ground", "base", "tok", "p", "members", "loop_match", "loop_T")}
    members = np.zeros(0, dtype=np.int64)
    for pay in rec["inc"]:
        m = parse(pay, bits, True)
        gz, gx, gy = np.frombuffer(m.plane, "<f4").astype(np.float64)
        Tg = np.asarray(align_ground(np.array([-gx, -gy, 1.0]), np.array([0.0, 0.0, gz])))
        tid = decode(m.tokens)
        codes = np.unpackbits(np.frombuffer(m.res, np.uint8))[:3 * len(tid) * bits].reshape(-1, bits)
        codes = (codes @ (1 << np.arange(bits - 1, -1, -1))).reshape(len(tid), 3)
        members = np.union1d(np.setxor1d(members, decode(m.flips).astype(np.int64)),
                             np.arange(m.base, m.base + len(tid)))
        for key, v in (("pose", pose_of(m.pose)), ("T_ground", Tg), ("base", m.base), ("tok", tid),
                       ("p", keypoints(tid, Tg, icfg, codes, bits)), ("members", members),
                       ("loop_match", [j for j, _ in m.loops]), ("loop_T", [pose_of(b) for _, b in m.loops])):
            dec[key].append(v)

    out = {"in_k": np.array(rec["k"]), "in_T_ws": np.array(rec["T_ws"]), "in_plane": np.array(rec["plane"]),
           "in_T_ground": np.array(rec["T_ground"]), "dec_pose": np.array(dec["pose"]),
           "dec_T_ground": np.array(dec["T_ground"]), "dec_base": np.array(dec["base"])}
    for name, rows, dtype, width in (("in_p", rec["p"], np.float64, 3), ("in_tok", rec["tok"], np.int64, None),
                                     ("in_ids", rec["ids"], np.int64, None),
                                     ("in_loop_match", [[j for j, _ in L] for L in rec["loops"]], np.int64, None),
                                     ("in_loop_T", [[T for _, T in L] for L in rec["loops"]], np.float64, 16),
                                     ("inc", [np.frombuffer(b, np.uint8) for b in rec["inc"]], np.uint8, None),
                                     ("dec_tok", dec["tok"], np.int64, None), ("dec_p", dec["p"], np.float64, 3),
                                     ("dec_members", dec["members"], np.int64, None),
                                     ("dec_loop_match", dec["loop_match"], np.int64, None),
                                     ("dec_loop_T", dec["loop_T"], np.float64, 16)):
        out[name], out[name + "_off"] = cat(rows, dtype, width)
    np.savez_compressed(HERE / "uplink_v1.npz", **out)
    hello = inc.hello()
    hello.update(robot="a", sensor=SENSOR, sequence=SEQ, frames=f"{LO}-{HI}", odometry="fastlio")
    (HERE / "uplink_v1_hello.json").write_text(json.dumps(hello, indent=1) + "\n")

    # sanity: each rebuilt keypoint lies near one of its keyframe's own (within its residual step)
    near = [cKDTree(p).query(q)[0] for p, q in zip(rec["all_p"], dec["p"]) if len(q)]
    near = np.concatenate(near)
    print(f"rebuilt keypoints to the robot's nearest: median {np.median(near):.3f} m, 99% {np.percentile(near, 99):.3f} m")
    n_new = np.diff(out["dec_tok_off"])
    print(f"{len(rec['k'])} keyframes, {sum(map(len, rec['inc']))} B, "
          f"{int(n_new.sum())} tracks sent, {len(out['dec_loop_match'])} closures")


if __name__ == "__main__":
    main(sys.argv[1])
