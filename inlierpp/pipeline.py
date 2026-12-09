"""The per-scan driver: GeLiFiSH -> candidates -> descriptors -> MSA -> InLiER matcher.

Per scan ``k`` (:meth:`Pipeline.update`):

1. GeLiFiSH takes the scan; the trajectory's arc length ``s[k]`` grows by the step.
2. The scan is a *candidate* if it lies at least ``min_dist`` (straight line) from the last one --
   MSA decides which become keyframes: its pose and GS's plane are kept, its descriptor is not
   built yet.  A crawl or a stop thus doesn't flood MSA's window with near-duplicates, which would
   shrink the mean step MSA bounds keyframe gaps by.
3. A candidate's descriptor is built once ``round(wait_mult N)`` *moving* scans have followed it,
   ``N`` being MSA's window: the tracks around it, ahead of the sensor too, have had the chance to
   turn persistent.  A scan moving less than :data:`STILL` does not count, so standing still adds
   no evidence and builds nothing.  The descriptor holds the persistent tracks within ``r`` of the
   candidate still seen within ``seen_within`` metres before it (:meth:`Pipeline._tracks`,
   :func:`inlierpp.descriptor.build`).  The wait is monotone in the candidate, so a FIFO queue
   releases them in order.
4. MSA takes the descriptor -- its compact MINT histogram -- and accepts a subset of its window of
   candidates as keyframes, its redundancy term scoring consecutive candidates with InLiER's MINT
   (l1 intersection).
5. Each new keyframe queries the database -- the keyframes at least ``exclude`` metres of
   trajectory behind it, which share no tracks with it -- through MINT, BEAM and verification, then
   joins it.  With ``gate`` set, only the keyframes near it in the robot's own odometry are
   candidates (:data:`GATE_XY`), the best ``shortlist.topk`` of them by MINT go on to BEAM, and with
   none near it the query is skipped.  Every verified match scoring at least ``threshold``
   (keypoint inlier ratio) is a loop closure, the rule of ``inlier run --threshold`` -- or, with ``fit`` set, every one whose
   :func:`inlierpp.register.refine` fit reaches it, posed by the refinement.  No back end yet: keyframes keep their given
   poses (:attr:`Pipeline.T_ws`).

:meth:`Pipeline.finish` builds the candidates still queued at the end of the sequence.  The
candidates of MSA's last, unfilled window never become keyframes.

For a viewer, :attr:`Pipeline.report` keeps GeLiFiSH's report of the last scan,
:attr:`Pipeline.built` the descriptors (:class:`Built`) the last ``update`` / ``finish`` built and
:attr:`Pipeline.queries` the place-recognition queries (:class:`Query`) it ran.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import numpy as np
from gelifish import Gelifish, Scan
from inlier import InLiER_Keypoints, InLiER_Matcher, InLiER_Tokens, mint_l1

from inlierpp import config as _config
from inlierpp.descriptor import build, ground_transform
from inlierpp.keyframes import KeyframeSampler
from inlierpp.register import refine

__all__ = ["Built", "Closure", "GATE_GROWTH", "GATE_XY", "GATE_Z", "Pipeline", "Query", "STILL", "Timers",
           "candidates"]

#: m: a scan moving less than this since the last one is standing still -- RMIP's own threshold
#: for "the same pose" (it drops such candidates from its window).
STILL = 0.01

#: inlierpp.closures.gate: a keyframe is a candidate only within GATE_XY m (xy) and GATE_Z m (z) of the
#: query, both growing by GATE_GROWTH m per metre of trajectory between the two (odometry drifts with the
#: loop's length).  Generous: FAST-LIO on HeLiPR Town3 (8.9 km, released GT) was off at true revisits by
#: at most 2.1 m in xy (0.11 % of the loop) and 10.2 m in z (0.33 %).  The xy base is place recognition's
#: reach, beyond drift (inlierpp.register.refine searches +-12 m).
GATE_XY, GATE_Z, GATE_GROWTH = 20.0, 5.0, 0.01


class Timers:
    """Wall-clock time per component (``with timers("name"): ...``): calls, total and slowest call, s.  A
    block inside another counts for itself only, so a run's components add up to the time spent in them."""

    def __init__(self) -> None:
        self.total: Dict[str, float] = {}
        self.calls: Dict[str, int] = {}
        self.peak: Dict[str, float] = {}
        self._open: List[list] = []                     # [name, started, own time so far], innermost last

    @contextmanager
    def __call__(self, name: str):
        now = perf_counter()
        if self._open:                                  # the block around this one stops counting
            self._open[-1][2] += now - self._open[-1][1]
        self._open.append([name, now, 0.0])
        try:
            yield
        finally:
            now = perf_counter()
            _, t0, own = self._open.pop()
            self.add(name, own + now - t0)
            if self._open:
                self._open[-1][1] = now

    def add(self, name: str, seconds: float, calls: int = 1) -> None:
        self.total[name] = self.total.get(name, 0.0) + seconds
        self.calls[name] = self.calls.get(name, 0) + calls
        self.peak[name] = max(self.peak.get(name, 0.0), seconds)

    def part(self, name: str, seconds: float) -> None:
        """Inside a block: ``seconds`` of it are ``name``'s (one call), a part the callee timed itself."""
        self._open[-1][2] -= seconds
        self.add(name, seconds)


@dataclass
class Closure:
    """A verified loop closure between keyframes ``query`` and ``match`` (their scan indices):
    ``p_match = T @ p_query``, sensor frames."""

    query: int
    match: int
    T: np.ndarray
    score: float                        # keypoint inlier ratio, or refine fit (inlierpp.closures.fit)


@dataclass
class Built:
    """One candidate's descriptor, as the pipeline built it."""

    k: int                              # candidate scan
    s: float                            # its arc length, m
    T_ws: np.ndarray
    hi: int                             # scan it was built at
    kp: InLiER_Keypoints
    tokens: InLiER_Tokens
    vec: np.ndarray                     # what MSA compared


@dataclass
class Query:
    """One keyframe's place-recognition query, as the pipeline ran it."""

    k: int                              # the keyframe
    # every candidate verified, BEAM order: (keyframe, keypoint inlier ratio; 0 failed,
    # refine fit; 0 unless inlierpp.closures.fit is set)
    verified: List[Tuple[int, float, float]] = field(default_factory=list)


def candidates(m: InLiER_Matcher, tokens: InLiER_Tokens, n: int, topv: int,
               timers: Optional[Timers] = None, near: Optional[set] = None, topk: int = 100
               ) -> List[Tuple[int, int]]:
    """``(database id, azimuth shift)`` of the best ``topv`` of the first ``n`` database entries
    for ``tokens``: MINT shortlist, then BEAM.  What gets verified.  ``near``: only these database
    ids (``inlierpp.closures.gate``): MINT scores only them, and its best ``topk`` go to BEAM, in
    place of InLiER's shortlist size (a share of the database, which the gate already bounds).
    ``timers`` times the two stages as "inlier.mint" and "inlier.beam"."""
    if n == 0 or len(tokens) == 0 or (near is not None and not near):
        return []
    tm = timers if timers is not None else (lambda name: nullcontext())
    with tm("inlier.mint"):
        if near is None:
            ids = m.shortlist(tokens, max_db_index=n, verbose=False).ids
        else:
            ids = m.shortlist(tokens, topk=topk, max_db_index=n, ids=near, verbose=False).ids
    if not ids:
        return []
    with tm("inlier.beam"):
        beam = m.beam_score(tokens, ids, verbose=False)
    return list(zip(beam.ids, beam.best_shifts))[:topv]


@dataclass
class _Candidate:
    k: int
    s: float
    m: int                              # moving scans up to and including it
    T_ws: np.ndarray
    plane: np.ndarray                   # GS's (gz, gx, gy) of its scan, sensor frame
    T_ground: np.ndarray


class Pipeline:
    """GeLiFiSH, MSA and InLiER over one registered scan stream."""

    def __init__(self, cfg: Optional[_config.Config] = None) -> None:
        self.cfg = cfg = cfg if cfg is not None else _config.load()
        ic = cfg.inlierpp.inlier
        self.gf = Gelifish(cfg.inlierpp.gelifish)
        # MSA's redundancy scored with InLiER's MINT (l1 intersection) on the compact histograms
        self.msa = KeyframeSampler(cfg.inlierpp.msa, similarity=partial(mint_l1, eps=ic.shortlist.eps))
        self.matcher = InLiER_Matcher(ic.inlier, ic.shortlist, ic.beam, verify_config=ic.verify)
        self.wait = round(cfg.inlierpp.descriptor.wait_mult * cfg.inlierpp.msa.window_size)   # moving scans before a descriptor
        self.s: List[float] = []                      # arc length per scan
        self.keyframes: Dict[int, Tuple[InLiER_Keypoints, InLiER_Tokens]] = {}
        self.T_ws: Dict[int, np.ndarray] = {}         # keyframe -> its given pose, sensor -> world
        self.planes: Dict[int, np.ndarray] = {}       # keyframe -> GS's plane (gz, gx, gy), what T_ground is of
        self.ids: Dict[int, np.ndarray] = {}          # keyframe -> its tracks' GeLiFiSH ids, keyframes[j]'s order
        self._db_s: List[float] = []                  # arc length per keyframe, insertion order
        self._db_t = np.zeros((0, 3))                 # and position, world frame
        self._db_k = np.zeros(0, dtype=np.int64)      # and id
        self._queue: deque = deque()
        self._t_prev: Optional[np.ndarray] = None
        self._t_cand: Optional[np.ndarray] = None     # the last candidate's position
        self._moving = 0                             # moving scans so far
        self.report = None                            # GeLiFiSH's report of the last scan
        self.built: List[Built] = []                  # what the last update / finish built
        self.queries: List[Query] = []                # and queried
        self.timers = Timers()                        # per component (the robot's timing report)

    def update(self, points: np.ndarray, T_ws: np.ndarray, stamp: Optional[float] = None
               ) -> List[Closure]:
        """One registered scan (sensor-frame points, sensor -> world pose); the closures it made."""
        with self.timers("pipeline"):
            return self._update(points, T_ws, stamp)

    def _update(self, points: np.ndarray, T_ws: np.ndarray, stamp: Optional[float]) -> List[Closure]:
        tm = self.timers
        T_ws = np.array(T_ws, dtype=np.float64)
        self.built, self.queries = [], []
        with tm("gelifish"):
            self.report = self.gf.update(Scan(points=points, T_ws=T_ws, stamp=stamp))
            for lane, dt in self.report.lanes.items():     # GeLiFiSH's own split; "gelifish" keeps the rest
                tm.part(f"gelifish.{lane}", dt)
        k, t = len(self.s), T_ws[:3, 3]
        step = 0.0 if self._t_prev is None else float(np.linalg.norm(t - self._t_prev))
        self.s.append(step if k == 0 else self.s[-1] + step)
        self._t_prev = t
        self._moving += k == 0 or step >= STILL
        if self._t_cand is None or np.linalg.norm(t - self._t_cand) >= self.cfg.inlierpp.msa.min_dist:
            self._t_cand = t
            plane = np.array(self.gf.ground.plane, dtype=np.float64)
            self._queue.append(_Candidate(k, self.s[k], self._moving, T_ws, plane, ground_transform(plane)))
        out: List[Closure] = []
        while self._queue and self._moving - self._queue[0].m >= self.wait:
            out += self._emit(self._queue.popleft())
        return out

    def finish(self) -> List[Closure]:
        """End of the sequence: build the candidates still waiting."""
        with self.timers("pipeline"):
            self.built, self.queries = [], []
            out: List[Closure] = []
            while self._queue:
                out += self._emit(self._queue.popleft())
            return out

    # ------------------------------------------------------------------

    def _tracks(self, c: _Candidate) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The candidate's tracks, world frame: ``(p, Sigma_shape, shape_ok, ids)`` of the persistent
        ones within ``r`` of it and still seen within ``seen_within`` metres before it.  GeLiFiSH never
        revives a retired track -- passing the same place again spawns new ones -- so this keeps
        an earlier pass out."""
        p = self.cfg.inlierpp.descriptor
        k0 = bisect_left(self.s, c.s - p.seen_within)
        # the live tracks and those retired from scan k0 on: one retired before it was last seen
        # before it too, so the filter below drops nothing it would have kept, and the snapshot
        # stays the last seen_within metres' tracks, not the whole map's
        kw = self.gf.keypoints_world(since=k0)
        keep = ((kw.last_scan >= k0)
                & (np.hypot(*(kw.p[:, :2] - c.T_ws[:2, 3]).T) <= p.r))
        if p.min_height is not None:                    # world -> the candidate's ground-aligned frame
            T = c.T_ground @ np.linalg.inv(c.T_ws)
            keep &= kw.p @ T[2, :3] + T[2, 3] >= p.min_height
        return kw.p[keep], kw.Sigma_shape[keep], kw.shape_ok[keep], kw.ids[keep].astype(np.int64)

    def _emit(self, c: _Candidate) -> List[Closure]:
        tm = self.timers
        with tm("descriptor.tracks"):
            p, S, ok, ids = self._tracks(c)
        with tm("descriptor.build"):
            kp, tokens, vec = build(p, S, ok, c.T_ws, c.T_ground, self.cfg.inlierpp.inlier.inlier)
        self.built.append(Built(c.k, c.s, c.T_ws, len(self.s) - 1, kp, tokens, vec))
        out: List[Closure] = []
        events, t0 = self.msa.rmip.optimization_events, perf_counter()
        picked = self.msa.update(c.k, c.T_ws, vec, data=(kp, tokens, c.s, c.T_ws, c.plane, ids))
        if self.msa.rmip.optimization_events != events:   # "msa" is the optimisations; adds stay in "pipeline"
            tm.part("msa", perf_counter() - t0)
        for j, (kp_j, tok_j, s_j, T_j, plane_j, ids_j) in picked:
            found = self._query(j, kp_j, tok_j, s_j, T_j[:3, 3])
            out += found
            self.matcher.add(j, tok_j)
            self._db_s.append(s_j)
            self._db_t = np.vstack([self._db_t, T_j[:3, 3]])
            self._db_k = np.append(self._db_k, j)
            self.keyframes[j] = (kp_j, tok_j)
            self.T_ws[j] = T_j
            self.planes[j] = plane_j
            self.ids[j] = ids_j
        return out

    def _query(self, j: int, kp: InLiER_Keypoints, tokens: InLiER_Tokens, s: float, t: np.ndarray
               ) -> List[Closure]:
        cc = self.cfg.inlierpp.closures
        n = bisect_right(self._db_s, s - cc.exclude)
        fit = cc.fit
        q = Query(j)
        self.queries.append(q)
        out: List[Closure] = []
        tm = self.timers
        near = None
        if cc.gate:                                     # keyframes within the gate, grown by the loop's length
            grow = GATE_GROWTH * (s - np.asarray(self._db_s[:n]))
            d = self._db_t[:n] - t
            ok = (np.hypot(d[:, 0], d[:, 1]) <= GATE_XY + grow) & (np.abs(d[:, 2]) <= GATE_Z + grow)
            near = set(self._db_k[:n][ok].tolist())
        ic = self.cfg.inlierpp.inlier
        found = candidates(self.matcher, tokens, n, ic.verify_topv, tm, near, ic.shortlist.topk)
        for i, shift in found:
            db_kp, db_tok = self.keyframes[i]
            with tm("inlier.verification"):
                v = self.matcher.verify(tokens, kp, db_tok, db_kp, azimuth_shift=shift, verbose=False)
            r = float(v.keypoint_inlier_ratio) if v.success else 0.0
            if fit is None:
                q.verified.append((i, r, 0.0))
                if v.success and r >= self.cfg.inlierpp.closures.threshold:
                    out.append(Closure(j, i, v.T_sensor, r))
                continue
            with tm("refine"):
                T, f = refine(np.asarray(kp.p), np.asarray(db_kp.p), v.T_sensor) if v.success else (v.T_sensor, 0.0)
            q.verified.append((i, r, f))
            if f >= fit:
                out.append(Closure(j, i, T, f))
        return out
