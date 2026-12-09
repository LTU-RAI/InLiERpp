"""inlierpp: one robot's front-end.  GeLiFiSH keypoints -> InLiER descriptors -> MSA keyframes -> loop
closures -> uplink payloads.

GeLiFiSH (persistent keypoint tracks over a rolling map) replaces InLiER's fixed n-scan submaps,
and MSA (opt-key's ``RMIP_Online``) decides which candidates become keyframes.  :class:`Pipeline`
wires them; :func:`load` reads a run's ``inlierpp`` and ``uplink`` sections; :class:`Uplink` turns
each new keyframe into the bytes the server reads (``PROTOCOL.md``).
"""
from inlierpp.config import Config, load
from inlierpp.descriptor import build, ground_transform
from inlierpp.keyframes import KeyframeSampler, Window
from inlierpp.pipeline import Built, Closure, Pipeline, Query
from inlierpp.uplink import Uplink, parse

__version__ = "0.2.0"
__all__ = ["Config", "load", "Pipeline", "Closure", "Built", "Query", "KeyframeSampler", "Window",
           "Uplink", "parse", "build", "ground_transform"]
