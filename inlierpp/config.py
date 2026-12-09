"""A run's YAML -> the robot's configuration: its ``inlierpp`` and ``uplink`` sections.

* ``inlierpp``: ``robot`` (the robot's name, the namespace of its ROS topics), ``gelifish``
  (overrides per GeLiFiSH section), ``msa`` (the candidate gate and
  opt-key's ``RMIP_Online`` arguments), ``descriptor`` (what a keyframe's descriptor holds),
  ``inlier`` (InLiER's own format, merged onto its packaged ``default.yaml``) and ``closures`` (the
  robot's own).  The detector keys GeLiFiSH and InLiER must agree on are set once, in
  ``inlier.encoder``, and written into GeLiFiSH's keypoint section; setting one under ``gelifish``
  is an error.
* ``uplink``: what the robot sends the server (:mod:`inlierpp.uplink`).

The same file may hold other packages' sections (Tok2Me's ``pipeline``, CoMMergepp's
``commergepp``, ...): they are left to them.  ``sensors.<name>`` holds per-sensor overrides in the
same layout: ``load(path, sensor)`` merges that one's over the rest.  Omitted keys keep the
dataclasses' defaults below, which ``config/inlierpp.yaml`` lists; unknown keys are an error.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml
from gelifish import Config as GelifishConfig
from gelifish import config as gf_config
from inlier.config import DEFAULT_CONFIG_PATH as INLIER_DEFAULT_PATH
from inlier.config import ResolvedConfig, deep_merge, resolve

__all__ = ["GELIFISH", "SHARED", "SECTIONS", "MsaConfig", "DescriptorConfig", "ClosuresConfig", "InlierppConfig",
           "UplinkConfig", "Config", "load"]

#: InLiER_Config field -> GeLiFiSH ``keypoints`` field: the detector both run
SHARED = {"N_h": "N_h", "z_min": "z_min", "z_max": "z_max", "cell_size": "cell_size",
          "xy_max": "xy_max", "window": "window", "shape_radius": "shape_radius",
          "shape_min_neighbors": "shape_min_points"}

#: GeLiFiSH keys whose default here is not GeLiFiSH's own, ``section.key -> value``; ``inlierpp.gelifish``
#: overrides them.  min_range: stage1's GeLiFiSH (bf551fc) loaded 5.0 from its config; v1.0.0's default is 3.0
GELIFISH = {"preprocess.min_range": 5.0}

#: the sections this package reads, and the keys they hold (None: keys of its own only)
SECTIONS = {"inlierpp": ("robot", "gelifish", "msa", "descriptor", "inlier", "closures"), "uplink": None}

#: a robot name: one or more ROS name tokens, joined by "/"
ROBOT = re.compile(r"[A-Za-z][A-Za-z0-9_]*(/[A-Za-z][A-Za-z0-9_]*)*")


@dataclass
class MsaConfig:
    min_dist: float = 0.5               # m, straight line: a scan is a candidate only this far from the last one
    window_size: int = 10
    alpha: float = 1.0
    beta: float = 1.0
    min_mult: float = 0.1
    max_mult: float = 5.0
    seed: int = 0


@dataclass
class DescriptorConfig:
    r: Optional[float] = None           # m, the cylinder (xy) around the candidate; None: InLiER's min(r_max, xy_max)
    seen_within: float = 100.0          # m of trajectory: tracks GeLiFiSH last saw further back are left out
    min_height: Optional[float] = None  # m over the candidate's ground plane: tracks below it are left
                                        # out of its descriptor (road surface a sensor keeps detecting)
    wait_mult: float = 2.0              # built after round(wait_mult x msa.window_size) moving scans


@dataclass
class ClosuresConfig:
    exclude: float = 50.0               # m of trajectory: matched only against keyframes this far behind
    threshold: float = 0.4              # keypoint inlier ratio a closure reaches
    fit: Optional[float] = None         # set: a closure is a candidate whose refine fit reaches this
                                        # (inlierpp.register), posed by it; None: InLiER's ratio, threshold
    gate: bool = False                  # true: matched only against keyframes near it in the odometry,
                                        # the gate growing with the loop's length (inlierpp.pipeline.GATE_XY)


@dataclass
class InlierppConfig:
    gelifish: GelifishConfig
    inlier: ResolvedConfig
    robot: str = ""                     # the robot's name: inlierpp_ros publishes under <robot>/inlierpp/; "": none
    msa: MsaConfig = field(default_factory=MsaConfig)
    descriptor: DescriptorConfig = field(default_factory=DescriptorConfig)
    closures: ClosuresConfig = field(default_factory=ClosuresConfig)


@dataclass
class UplinkConfig:
    incremental: bool = True            # each track sent once, keyframes rebuilt by the server from
                                        # them (inlierpp.uplink.Link); false: every keyframe in full
    residual_bits: int = 4              # per axis, each keypoint's place in its token's bin, sent with
                                        # the tokens; 0: none, the server has the bins' centres


@dataclass
class Config:
    inlierpp: InlierppConfig
    uplink: UplinkConfig = field(default_factory=UplinkConfig)


def _check(data: dict, where: str) -> None:
    for sec, subs in SECTIONS.items():
        val = data.get(sec) or {}
        if not isinstance(val, dict):
            raise ValueError(f"{where}: {sec} must be a mapping")
        if subs is not None and set(val) - set(subs):
            raise ValueError(f"{where}: unknown {sec} subsection(s) {sorted(set(val) - set(subs))}; "
                             f"{sec} holds {', '.join(subs)}")


def load(path: Optional[Path | str] = None, sensor: Optional[str] = None) -> Config:
    """The ``inlierpp`` and ``uplink`` sections of the YAML at ``path`` (None: every default), with
    ``sensors.<sensor>``'s overrides merged over them when given, validated."""
    data: dict = {}
    where = "defaults"
    if path is not None:
        p = Path(path).expanduser()
        where = str(p)
        data = yaml.safe_load(p.read_text()) or {}
    _check(data, where)
    over = ((data.get("sensors") or {}).get(sensor) or {}) if sensor else {}
    _check(over, f"{where}: sensors.{sensor}")
    data = {sec: deep_merge(data.get(sec) or {}, over.get(sec) or {}) for sec in SECTIONS}
    sub = lambda name: (data["inlierpp"].get(name) or {})   # noqa: E731

    msa = MsaConfig(**sub("msa"))
    desc = DescriptorConfig(**sub("descriptor"))
    clo = ClosuresConfig(**sub("closures"))
    up = UplinkConfig(**data["uplink"])
    if not isinstance(clo.gate, bool):
        raise ValueError(f"{where}: inlierpp.closures.gate is true or false")
    if not 0 <= up.residual_bits <= 8:
        raise ValueError(f"{where}: uplink.residual_bits is 0-8")
    robot = data["inlierpp"].get("robot") or ""
    if robot and not (isinstance(robot, str) and ROBOT.fullmatch(robot)):
        raise ValueError(f"{where}: inlierpp.robot {robot!r} is not a ROS name: letters, digits and _, "
                         f"each part starting with a letter, parts joined by /")

    base = yaml.safe_load(INLIER_DEFAULT_PATH.read_text())
    ic = resolve(deep_merge(base, sub("inlier")), mode="deploy")
    over_gf = {f"{sec}.{key}": val for sec, kv in sub("gelifish").items() for key, val in (kv or {}).items()}
    clash = sorted(k for k in over_gf if k.partition(".")[0] == "keypoints"
                   and k.partition(".")[2] in SHARED.values())
    if clash:
        raise ValueError(f"{where}: {clash} are InLiER's detector keys; set them under inlierpp.inlier.encoder")
    over_gf.update({f"keypoints.{g}": getattr(ic.inlier, i) for i, g in SHARED.items()})
    gc = gf_config.load(None, {**GELIFISH, **over_gf})
    gc.keypoints.shape_radius = ic.inlier.shape_radius / gc.keypoints.voxel()   # metres -> buffer voxels

    if desc.r is None:
        desc.r = float(min(ic.inlier.r_max, ic.inlier.xy_max))
    if (msa.min_dist < 0 or desc.wait_mult < 0 or desc.r <= 0 or desc.seen_within < 0
            or not clo.threshold > 0 or (clo.fit is not None and not 0 < clo.fit <= 1)):
        # threshold 0 would accept every verified pair: a failed verification scores exactly 0
        raise ValueError(f"{where}: needs inlierpp.msa.min_dist >= 0, inlierpp.descriptor wait_mult >= 0, r > 0, "
                         f"seen_within >= 0, inlierpp.closures threshold > 0 and 0 < fit <= 1")
    return Config(InlierppConfig(gc, ic, robot, msa, desc, clo), up)
