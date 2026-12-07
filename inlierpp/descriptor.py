"""One candidate's descriptor from GeLiFiSH's persistent tracks, in InLiER's format.

InLiER encodes a scan in its own frame: keypoints in the sensor frame, ``T_ground`` taking that
frame to the ground-aligned one (the plane's normal on +z, the ground at z = 0), and one token per
keypoint from its height, range and azimuth there and the shape class of the points around it.
Here the keypoints are GeLiFiSH's tracks, so:

* the plane is GS's, of the candidate's own scan (``gf.ground.plane``, sensor frame), aligned the
  way InLiER aligns its RANSAC plane (:func:`ground_transform`);
* the tracks are the ones the caller picked (the pipeline: GeLiFiSH's live persistent tracks at the
  candidate's own scan), given in the world frame;
* the shape class comes from the track's ``Sigma_shape`` instead of a PCA of raw points, by
  InLiER's rule (``inlier.classify_shape``), and the tokens are InLiER's keypoint-mode tokenize
  with those classes (``inlier.tokenize_with_classes``).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from inlier import (InLiER_Config, InLiER_Keypoints, InLiER_Tokens, align_ground, classify_shape,
                    mint_vector, tokenize_with_classes)

__all__ = ["ground_transform", "build"]


def ground_transform(plane) -> np.ndarray:
    """(4, 4) sensor -> ground-aligned for GS's plane ``(gz, gx, gy)``: ``z = gz + gx x + gy y``."""
    gz, gx, gy = (float(v) for v in plane)
    return np.asarray(align_ground(np.array([-gx, -gy, 1.0]), np.array([0.0, 0.0, gz])))


def build(p: np.ndarray, Sigma_shape: np.ndarray, shape_ok: np.ndarray, T_ws: np.ndarray,
          T_ground: np.ndarray, cfg: InLiER_Config
          ) -> Tuple[InLiER_Keypoints, InLiER_Tokens, np.ndarray]:
    """``(keypoints, tokens, MSA vector)`` of the candidate at pose ``T_ws`` (sensor -> world).

    ``p`` (K, 3), ``Sigma_shape`` (K, 3, 3) and ``shape_ok`` (K,) are its tracks in the world
    frame, as GeLiFiSH gives them; ``T_ground`` is :func:`ground_transform` of its plane.  The MSA
    vector is the compact MINT histogram over (range, shape), L1-normalised.
    """
    R, t = T_ws[:3, :3], T_ws[:3, 3]
    kp = InLiER_Keypoints(p=(np.asarray(p, dtype=np.float64) - t) @ R, T_ground=T_ground)
    # InLiER measures a shape's inclination in the frame of its points: the sensor's.
    covs = np.einsum("ji,njk,kl->nil", R, np.asarray(Sigma_shape, dtype=np.float64), R)
    shape_class, _ = classify_shape(covs, shape_ok, cfg.N_s)
    tokens = tokenize_with_classes(kp, shape_class, cfg)
    h = mint_vector(tokens.token_id, cfg)
    return kp, tokens, h / max(h.sum(), 1.0)
