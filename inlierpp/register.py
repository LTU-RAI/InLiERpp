"""Registration past InLiER's verify: :func:`refine`.

InLiER pairs keypoints by token -- the same height, range and azimuth bin in either scan's frame
-- so two scans taken a few metres apart register nearly on top of each other: true places come
out off by about the distance between the two sensors (HeLiPR Town1 Ouster x Town2 Avia: 4.5 m
off at 3-6 m apart, 7.9 m at 6-10 m).  Its rotation is good, so :func:`refine` keeps it, finds
the translation on a grid, and finishes with point-to-point ICP on the keypoints themselves.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

__all__ = ["FIT", "GRID", "GRID_POINTS", "GRID_STEP", "ICP_GATES", "ICP_ITERS", "refine"]

#: m: :func:`refine`'s search for the translation InLiER misses, either way in x and y, and its step
GRID, GRID_STEP = 12.0, 1.0
#: m: ICP's correspondence gates, coarse to fine, and its iterations at each
ICP_GATES, ICP_ITERS = (3.0, 2.0, 1.0, 0.5), 15
#: m: a keypoint fits within this of the other side's, for :func:`refine`'s score
FIT = 0.5
#: keypoints of ``P`` the x-y search scores each shift by, at most (evenly spaced)
GRID_POINTS = 256


def refine(P: np.ndarray, Q: np.ndarray, T: np.ndarray, fit: float = FIT, gates: Sequence[float] = ICP_GATES,
           near: float = 1.0) -> Tuple[np.ndarray, float]:
    """``Q ~ T P`` refined from ``T`` (InLiER's: its rotation is good, its translation pulled to
    nought): the x-y shift within ``GRID`` putting the most of ``P`` within ``near`` of ``Q``, then
    point-to-point ICP over ``gates``.  Returns it and its fit, the share of ``P`` within
    ``fit`` of ``Q`` (HeLiPR Town1 Ouster x Town2 Avia submaps: true places ~0.11, false <= 0.05).
    The defaults are for real or residual-coded keypoints; bin centres need all three wider."""
    if len(P) < 10 or len(Q) < 10:
        return T, 0.0
    tree = cKDTree(Q)
    Pt = P[::max(1, len(P) // GRID_POINTS)] @ T[:3, :3].T + T[:3, 3]
    steps = np.arange(-GRID, GRID + 1e-9, GRID_STEP)
    best, shift = -1.0, (0.0, 0.0)
    for dx in steps:
        for dy in steps:
            d, _ = tree.query(Pt + (dx, dy, 0.0), distance_upper_bound=near)
            f = float(np.mean(np.isfinite(d)))
            if f > best:
                best, shift = f, (dx, dy)
    T = T.copy()
    T[:2, 3] += shift
    for gate in gates:
        for _ in range(ICP_ITERS):
            Pt = P @ T[:3, :3].T + T[:3, 3]
            d, j = tree.query(Pt, distance_upper_bound=gate)
            ok = np.isfinite(d)
            if ok.sum() < 10:
                return T, 0.0
            a, b = Pt[ok], Q[j[ok]]
            ma, mb = a.mean(0), b.mean(0)
            U, _, Vt = np.linalg.svd((a - ma).T @ (b - mb))
            R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
            dT = np.eye(4)
            dT[:3, :3], dT[:3, 3] = R, mb - R @ ma
            T = dT @ T
    d, _ = tree.query(P @ T[:3, :3].T + T[:3, 3], distance_upper_bound=fit)
    return T, float(np.mean(np.isfinite(d)))
