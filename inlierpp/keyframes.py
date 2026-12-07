"""MSA keyframe selection: opt-key's ``RMIP_Online`` over a stream of candidates.

As in the paper, every candidate goes to RMIP and RMIP sets the keyframe spacing itself:
``[min_mult, max_mult]`` x its running mean of the step between candidates.  Given a
``similarity``, RMIP's redundancy term scores consecutive candidates with it in place of its
``1 / (1 + L2)`` (the pipeline passes InLiER's MINT); the information term is RMIP's.  On top of
RMIP this keeps each candidate's payload until RMIP has decided it, and a snapshot of RMIP's last
optimisation (:class:`Window`) for viewers and logs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
from optkey import RMIP_Online

from inlierpp.config import MsaConfig

__all__ = ["KeyframeSampler", "Window"]


@dataclass
class Window:
    """RMIP's window at its last optimisation, and every subset it scored there."""

    indices: List[int]                  # candidate scan indices, window order
    poses: np.ndarray                   # (n, 4, 4) sensor -> world
    chosen: List[int]                   # the subset it accepted; its first is the previous pick
    delta_min: float                    # m, the gap bounds it optimised under
    delta_max: float
    ms: float                           # how long the RMIP call that optimised it took
    # Every subset that passed the gap bounds, as candidate scan indices (none: it fell back), and
    # its terms, min-max normalised across them as RMIP compares them; it picks the lowest objective
    # (alpha + rmt) / (beta + ipt).
    subsets: List[List[int]] = field(default_factory=list)
    rmt: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ipt: np.ndarray = field(default_factory=lambda: np.zeros(0))
    objective: np.ndarray = field(default_factory=lambda: np.zeros(0))


class KeyframeSampler:
    """``RMIP_Online`` over a stream of candidates ``(index, pose, vector, payload)``."""

    def __init__(self, cfg: Optional[MsaConfig] = None,
                 similarity: Optional[Callable[[np.ndarray, np.ndarray], float]] = None) -> None:
        """``similarity(q, d)`` on the candidates' vectors scores redundancy in RMIP's place;
        ``None`` keeps RMIP's own."""
        cfg = cfg if cfg is not None else MsaConfig()
        self.rmip = RMIP_Online(window_size=cfg.window_size, n_neighbours=0, alpha=cfg.alpha, beta=cfg.beta,
                                min_mult=cfg.min_mult, max_mult=cfg.max_mult, seed=cfg.seed,
                                similarity=similarity)
        self.draws = 0                                # calls on which RMIP drew (its Jacobian fallback)
        self._data: dict = {}
        self.window: Optional[Window] = None
        self.ms = 0.0                                 # the last RMIP call, as RMIP times it

    def update(self, k: int, T_ws: np.ndarray, vec: np.ndarray, data: Any = None
               ) -> List[Tuple[int, Any]]:
        """Give MSA candidate ``k``; return ``(index, payload)`` of every candidate it accepted now."""
        self._data[k] = data
        pose = np.array(T_ws, dtype=np.float64)
        r = self.rmip
        events = r.optimization_events
        # The window it may optimise over now: what it holds, plus this candidate.
        seen = {kf.index: kf.pose for kf in r.window_keyframes.keyframes}
        seen[int(k)] = pose
        before = r.rng.get_state()
        accepted = r.update(int(k), pose, np.asarray(vec, dtype=np.float64))
        after = r.rng.get_state()
        self.draws += int(after[2] != before[2] or not np.array_equal(after[1], before[1]))
        self.ms = r.ms
        if r.optimization_events != events:
            self.window = self._snapshot(seen)
        picks = [(j, self._data[j]) for j in accepted]
        # Candidates behind the window are decided; the accepted ones were returned above.
        win = r.window_keyframes
        first = win[0].index if len(win) else k
        for j in [j for j in self._data if j < first]:
            del self._data[j]
        return picks

    def _snapshot(self, seen: dict) -> Window:
        r = self.rmip
        idx = [int(i) for i in r.last_optimized_window_indices]
        w = Window(idx, np.stack([seen[i] for i in idx]), [int(i) for i in r.last_optimal_subset],
                   float(r.delta_min), float(r.delta_max), self.ms)
        if r.last_scores is not None:
            subsets, w.rmt, w.ipt, w.objective = r.last_scores
            w.subsets = [[idx[i] for i in s] for s in subsets]
        return w

    @property
    def indices(self) -> List[int]:
        """Every accepted candidate so far, in order."""
        return [kf.index for kf in self.rmip.keyframes]
