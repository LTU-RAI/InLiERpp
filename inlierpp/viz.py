"""The live viewer of one robot: ``python -m inlierpp.viz --seq <dir> --frames A-B --poses fastlio``.

GeLiFiSH's viewer -- the rolling map, the scan with its ground and moving labels, every track,
the ground plane -- with inlierpp on top:

* keyframes on the trajectory, and the loop closures between them, at the given poses (one robot
  has no back end);
* MSA's live window, one pose triad per candidate it is still deciding on.  A candidate it
  rejects leaves the window and its triad goes with it; one it accepts stays as a keyframe;
* one descriptor (the newest, or a keyframe picked in "InLiER"): its pose triad, and InLiER's
  H / R / A images of its tokens;
* given the ground truth beside other poses (``--poses fastlio``), its trajectory, moved onto the
  run's first pose, to compare against;
* a scan or keypoints coloured "flat" take the viewer's own paint, picked in "viz".

Windows:

* "viz": playback, and every layer toggle, size and colour, GeLiFiSH's and ours;
* "GeLiFiSH": the last scan's update time, ground height and labels, scan and rolling-map
  sizes, detections, and active, candidate and persistent tracks;
* "InLiER": the database (every keyframe so far), the closures, that query's top candidate
  (``query -> match``, its score, accepted or rejected), and the descriptor picker;
* "MSA window": the window MSA last optimised over, and the subsets it scored there, best first --
  which members each held, its redundancy and information terms and the objective it was ranked
  by;
* the descriptor images.

:class:`Viewer` subclasses :class:`gelifish.viz.Viewer`: the window, camera, scene anchoring and
the play / pause / step pump are its.  Any driver feeds it one :meth:`Pipeline.update` at a time
(:meth:`Viewer.on_update`), whatever the poses come from; :func:`main` plays a recorded sequence.
pyridescence loads when a :class:`Viewer` is made, not on import.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from gelifish import viz as _gf_viz
from gelifish.viz import AXIS_LENGTH, AXIS_THICKNESS, COV_MODES, KP_MODES, POINT_MODES
from gelifish.viz import Viewer as _GelifishViewer
from inlier.viz.live import CLOSURE_COLOR, LiveViewer

from inlierpp.config import load
from inlierpp.pipeline import Built, Pipeline

__all__ = ["Viewer", "axes", "main"]

#: Keyframe nodes, the trajectory and the flat paint: matplotlib's default blue (tab:blue, #1f77b4).
MPL_BLUE = (31 / 255, 119 / 255, 180 / 255, 1.0)
#: The ground-truth trajectory: matplotlib's purple (tab:purple, #9467bd).
MPL_PURPLE = (148 / 255, 103 / 255, 189 / 255, 1.0)
#: Panel defaults, m: keyframe node size, trajectory thickness, pose triad length (GeLiFiSH's).
KF_SIZE = 1.2
TRAJ_SIZE = 0.3
AXIS_SIZE = AXIS_LENGTH
CLOSURE_THICKNESS = 0.3
#: Default keypoint paint: the scan's, its RGB scaled by this.
KP_SHADE = 0.75
#: Subsets listed in the MSA window, best first.
TOP_SUBSETS = 10
#: Accepted / rejected, for the latest query's top candidate.
GREEN = np.array([0.3, 0.85, 0.3, 1.0], dtype=np.float32)
RED = np.array([0.95, 0.3, 0.3, 1.0], dtype=np.float32)
#: Our panel's settings, kept between runs: read on start, written on exit with gelifish's (which
#: stay in its own file).
SETTINGS = (Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
            / "inlierpp" / "viz.json")
_SAVED = ("_show_kfs", "_show_window", "_show_closures", "_show_gt",
          "_axis_size", "_kf_size", "_traj_size")
_PAINTS = ("_scan_paint", "_kp_paint")
#: Triad colours, x y z: GeLiFiSH's pose triad's.
_AXIS_RGBA = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0.45, 1, 1]], dtype=np.float32)


def _saved() -> dict:
    """:data:`SETTINGS` as last written; empty if missing or broken."""
    try:
        saved = json.loads(SETTINGS.read_text())
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


def axes(poses: np.ndarray, length: float = AXIS_LENGTH) -> Tuple[np.ndarray, np.ndarray]:
    """``(segments (6n, 3), rgba (6n, 4))``: one pose triad per ``(n, 4, 4)`` pose, as segment
    pairs in the pose triad's colours, so many fit in one drawable."""
    T = np.asarray(poses, dtype=np.float64).reshape(-1, 4, 4)
    o = T[:, :3, 3]
    tips = o[:, None, :] + length * T[:, :3, :3].transpose(0, 2, 1)       # (n, axis, xyz)
    segs = np.stack([np.repeat(o[:, None, :], 3, axis=1), tips], axis=2).reshape(-1, 3)
    return segs, np.tile(np.repeat(_AXIS_RGBA, 2, axis=0), (len(T), 1))


class Viewer(_GelifishViewer):
    """GeLiFiSH's viewer over the pipeline's GeLiFiSH, with the pipeline's own layers on top."""

    # InLiER's H / R / A descriptor images; reads _grid, _viewer and _glk, which this viewer has
    _panels = LiveViewer._panels

    def __init__(self, pipeline: Pipeline, *, sigma: Optional[float] = None, title: str = "inlierpp") -> None:
        super().__init__(pipeline.gf, sigma=sigma, title=title)
        self._pl = pipeline
        self._scan_paint = np.array(MPL_BLUE, dtype=np.float32)
        self._kp_paint = self._scan_paint * np.float32([KP_SHADE] * 3 + [1.0])
        ic = pipeline.cfg.inlierpp.inlier.inlier
        self._grid = (ic.N_h, ic.N_r, ic.N_s, ic.N_a)
        # every built candidate is kept (~15 kB each) so any keyframe can be picked;
        # keep keyframes only if a city-scale run makes this matter.
        self._built: Dict[int, Built] = {}
        self._xyz: List[np.ndarray] = []                         # sensor position per scan
        self._closures: list = []
        self._gt: List[np.ndarray] = []                          # GT position per scan, run's frame
        self._align: Optional[np.ndarray] = None                 # GT -> the run's frame
        self._pr: Optional[Tuple[int, int, float, float]] = None  # latest query, top-1, ratio, fit
        self._sel: Optional[int] = None
        self._follow_latest = True
        self._kf_pick = 0
        self._show_kfs = self._show_window = self._show_closures = self._show_gt = True
        self._kf_size, self._traj_size, self._axis_size = KF_SIZE, TRAJ_SIZE, AXIS_SIZE
        self._axis_at: Optional[float] = None  # the triad size self._axis_drawable was built at
        self._T: Optional[np.ndarray] = None   # the last pose, for the current triad
        self._window = None                   # the Window the MSA panel shows
        # Ours after our defaults; gelifish read its own in its __init__, before these existed.
        self._load_pp_settings()
        # gelifish registered its panel as "gelifish", on self._ui (ours: the "viz" window)
        self._viewer.register_ui_callback("gelifish", self._gf_ui)
        self._viewer.register_ui_callback("viz", self._ui)
        self._viewer.register_ui_callback("inlier", self._inlier_ui)
        self._viewer.register_ui_callback("msa window", self._msa_ui)

    # -- settings ----------------------------------------------------------

    def _load_pp_settings(self) -> None:
        saved = _saved()
        for k in _SAVED:
            v = saved.get(k)
            if type(v) is type(getattr(self, k)):
                setattr(self, k, v)
        for k in _PAINTS:
            try:
                v = np.array(saved[k], dtype=np.float32)
            except (KeyError, TypeError, ValueError):
                continue
            if v.shape == (4,):
                setattr(self, k, v)

    def save_settings(self) -> None:
        """gelifish's settings to its file, ours to :data:`SETTINGS` (gelifish registered this
        for exit)."""
        super().save_settings()
        saved = {k: getattr(self, k) for k in _SAVED}
        saved.update({k: getattr(self, k).tolist() for k in _PAINTS})
        try:
            SETTINGS.parent.mkdir(parents=True, exist_ok=True)
            SETTINGS.write_text(json.dumps(saved, indent=1))
        except OSError:
            pass

    # -- the stream hooks --------------------------------------------------

    def on_update(self, stamp: float, T_ws: np.ndarray, closures,
                  T_gt: Optional[np.ndarray] = None) -> bool:
        """Draw one :meth:`Pipeline.update` (``closures`` is what it returned), with the scan's
        ground-truth pose if the run's poses are not it.  ``False`` once the window is closed."""
        if self.closed():
            return False
        T_ws = np.asarray(T_ws, dtype=np.float64)
        self._anchor(T_ws)
        self._T = T_ws
        self._xyz.append(T_ws[:3, 3].copy())
        if T_gt is not None:
            if self._align is None:
                self._align = T_ws @ np.linalg.inv(T_gt)
            self._gt.append((self._align @ T_gt)[:3, 3])
        self._take(closures)
        # gelifish draws its own one-pixel trajectory once its list holds two points; ours is
        # drawn instead, so its list keeps only the newest pose (which `follow` still reads).
        self._traj.clear()
        # Last: it renders, and while paused it is where the run waits.
        return self.on_frame(self._pl.report, stamp, T_ws)

    def finish(self, closures=()) -> None:
        """Draw what :meth:`Pipeline.finish` built and closed, then hold the window open."""
        if not self.closed():
            self._take(closures)
        super().finish()

    def _take(self, closures) -> None:
        """Pick up what the pipeline just built and closed, and redraw our layers."""
        pl = self._pl
        for b in pl.built:
            self._built[b.k] = b
        for q in pl.queries:
            if q.verified:
                self._pr = (q.k, *max(q.verified, key=lambda v: v[1]))
        self._closures += list(closures)
        self._window = pl.msa.window
        if self._follow_latest and pl.built:
            self._select(pl.built[-1].k)
        self._draw_pipeline()

    def _select(self, k: int) -> None:
        if k != self._sel and k in self._built:
            self._sel = k
            self._panels(self._built[k].tokens)

    # -- drawing -----------------------------------------------------------

    def _draw(self) -> None:
        """gelifish's, with this viewer's flat paints: gelifish reads them as module constants."""
        # shortcut: swaps gelifish's constants around the call; drop it once gelifish's Viewer
        # keeps its flat colours per instance
        saved = _gf_viz.SCAN_FLAT, _gf_viz.KP_FLAT
        _gf_viz.SCAN_FLAT, _gf_viz.KP_FLAT = tuple(self._scan_paint), tuple(self._kp_paint)
        try:
            super()._draw()
        finally:
            _gf_viz.SCAN_FLAT, _gf_viz.KP_FLAT = saved

    def _paints(self, imgui) -> bool:
        """Pickers for the flat paints in use; whether one moved."""
        moved = False
        for mode, attr, label in ((self._scan_color, "_scan_paint", "scan paint"),
                                  (self._kp_color, "_kp_paint", "keypoint paint")):
            if mode == "flat":
                changed, v = imgui.color_edit4(label, getattr(self, attr), imgui.ColorEditFlags_NoAlpha)
                setattr(self, attr, np.asarray(v, dtype=np.float32))
                moved |= changed
        return moved

    def _axis(self):
        """The pose triad at the panel's size (gelifish's is fixed): the current pose, the selected
        descriptor's and, at the same size, MSA's window."""
        if self._axis_drawable is None or self._axis_at != self._axis_size:
            segs, rgba = axes(np.eye(4), self._axis_size)
            self._axis_drawable = self._glk.Lines(self._axis_thickness(), segs.astype(np.float32), rgba)
            self._axis_at = self._axis_size
        return self._axis_drawable

    def _axis_thickness(self) -> float:
        return self._axis_size * AXIS_THICKNESS / AXIS_LENGTH     # gelifish's proportions

    def _nodes(self, name: str, show: bool, P, color, size: float) -> None:
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        if not show or not len(P):
            self._viewer.remove_drawable(name)
            return
        self._viewer.update_points(
            name, self._local(P), self._guik.FlatColor(*color).set_point_shape(size, True, True))

    def _segments(self, name: str, show: bool, pairs, rgba, thickness: float) -> None:
        """Segment pairs in one colour (``rgba`` (4,)) or one per vertex (``rgba`` (m, 4))."""
        pairs = np.asarray(pairs, dtype=np.float64).reshape(-1, 3)
        if not show or not len(pairs):
            self._viewer.remove_drawable(name)
            return
        rgba = np.asarray(rgba, dtype=np.float32)
        if rgba.ndim == 1:
            rgba = np.tile(rgba, (len(pairs), 1))
        self._lines(name, self._local(pairs), rgba, thickness)

    def _draw_pipeline(self) -> None:
        """Trajectory, keyframes, MSA's live window, closures and the selected descriptor."""
        pl, built, T = self._pl, self._built, self._pl.T_ws
        P = np.asarray(self._xyz).reshape(-1, 3)
        self._segments("pp/traj", True, np.stack([P[:-1], P[1:]], axis=1), MPL_BLUE, self._traj_size)
        G = np.asarray(self._gt).reshape(-1, 3)
        self._segments("pp/gt", self._show_gt, np.stack([G[:-1], G[1:]], axis=1), MPL_PURPLE, self._traj_size)
        self._nodes("pp/kfs", self._show_kfs, [T[k][:3, 3] for k in pl.msa.indices if k in T],
                    MPL_BLUE, self._kf_size)
        win = [kf.index for kf in pl.msa.rmip.window_keyframes.keyframes if kf.index in built]
        self._segments("pp/window", self._show_window,
                       *axes(np.reshape([built[k].T_ws for k in win], (-1, 4, 4)), self._axis_size),
                       self._axis_thickness())
        if self._T is not None:              # gelifish's, redrawn so the size knob acts while paused
            self._triad("cur/pose", self._T)
        self._segments("pp/closures", self._show_closures,
                       [[T[c.query][:3, 3], T[c.match][:3, 3]] for c in self._closures
                        if c.query in T and c.match in T], CLOSURE_COLOR, CLOSURE_THICKNESS)
        b = built.get(self._sel)
        if b is None:
            self._viewer.remove_drawable("pp/desc/pose")
        else:
            self._triad("pp/desc/pose", b.T_ws)

    def _triad(self, name: str, T_ws: np.ndarray) -> None:
        pose = np.array(T_ws, dtype=np.float64)
        pose[:3, 3] -= self._origin
        self._viewer.update_drawable(name, self._axis(), self._guik.VertexColor(pose.astype(np.float32)))

    # -- ui ----------------------------------------------------------------

    #: Our layer toggles: label (unique beside gelifish's), attribute.
    TOGGLES = (("kf nodes", "_show_kfs"), ("msa window", "_show_window"),
               ("closures", "_show_closures"), ("gt traj", "_show_gt"))

    #: Our size sliders: label, attribute, range (m).
    SIZES = (("axis size", "_axis_size", 0.5, 10.0), ("node size", "_kf_size", 0.1, 5.0),
             ("traj size", "_traj_size", 0.02, 2.0))

    def _state(self) -> tuple:
        attrs = [t[1] for t in self.TOGGLES + self.SIZES]
        return tuple(getattr(self, a) for a in attrs) + (self._sel,)

    def _ui(self) -> None:
        """The "viz" window: playback, and every layer toggle, size and colour -- GeLiFiSH's,
        laid out here rather than in its panel (whose stats go to "GeLiFiSH"), then ours."""
        imgui = self._imgui
        before = self._state()
        imgui.begin("viz")
        s = self._pl.s[-1] if self._pl.s else 0.0
        imgui.text(f"scan {self._index}   t {self._stamp:.3f}   s {s:.1f} m")
        if imgui.button("pause" if self._playing else "play"):
            self._playing = not self._playing
        imgui.same_line()
        if imgui.button("step"):
            self._step = True
        imgui.same_line()
        if imgui.button("close"):
            self._viewer.close()
        _, self._fps_cap = imgui.slider_float("fps (0 = free)", self._fps_cap, 0.0, 60.0, "%.0f")
        imgui.separator()

        chk, sld, cmb = self._checkbox, self._slider, self._combo
        chk("buffer", "_show_buffer")
        imgui.same_line()
        chk("scan", "_show_scan")
        imgui.same_line()
        chk("ground", "_show_ground")
        chk("ground labels", "_show_ground_labels")
        imgui.same_line()
        chk("moving" if self._est.cfg.mos.enabled else "moving (mos off)", "_show_moving")
        chk("keypoints", "_show_kp")
        imgui.same_line()
        chk("candidates", "_show_candidates")
        imgui.same_line()
        chk("ellipsoids", "_show_cov")
        _, self._follow = imgui.checkbox("follow", self._follow)
        cmb("covariance", "_cov_mode", COV_MODES)
        sld("sigma", "_sigma", 1.0, 20.0, "%.0f")
        for i, (label, attr) in enumerate(self.TOGGLES):
            if i:
                imgui.same_line()
            _, v = imgui.checkbox(label, getattr(self, attr))
            setattr(self, attr, v)
        imgui.separator()

        sld("keypoint size", "_kp_size", 0.05, 1.0, "%.2f")
        sld("scan size", "_scan_size", 0.02, 0.3, "%.3f")
        sld("buffer size", "_buffer_size", 0.01, 0.2, "%.3f")
        for label, attr, lo, hi in self.SIZES:
            _, v = imgui.slider_float(label, getattr(self, attr), lo, hi, "%.2f")
            setattr(self, attr, v)
        cmb("keypoint color", "_kp_color", KP_MODES)
        cmb("scan color", "_scan_color", POINT_MODES)
        cmb("buffer color", "_buffer_color", POINT_MODES)
        self._dirty |= self._paints(imgui)
        imgui.end()
        # A knob moved while paused redraws the frame on screen; while playing the next frame does.
        if self._dirty and not self._playing and self._lab is not None:
            self._draw()
        self._dirty = False
        if self._state() != before:
            self._draw_pipeline()

    def _gf_ui(self) -> None:
        """The "GeLiFiSH" window: the last scan's update time, ground, labels and keypoint
        counters."""
        imgui, r = self._imgui, self._report
        imgui.begin("GeLiFiSH")
        imgui.text(f"update {getattr(r, 'dt_ms', 0.0):.1f} ms   "
                   f"ground z {getattr(r, 'ground_z', 0.0):+.2f} m")
        imgui.text(f"labelled  ground {self._n_labels[0]}   moving {self._n_labels[1]}")
        imgui.text(f"tracks drawn {self._n_drawn[0]}   alive {self._n_drawn[1]}")
        imgui.separator()
        kr = getattr(r, "keypoints", None)

        def n(obj, attr: str) -> int:
            return getattr(obj, attr, 0)
        # Candidates are dropped, never retired, so the live ones are every track not persistent.
        for label, v in (("scan pts", n(r, "n_points_voxelized")),          # preprocessed
                         ("buffer pts", n(kr, "n_buffer_points")),
                         ("detections", n(kr, "n_detections")),             # this scan
                         ("active", n(kr, "n_active")),                     # tracks in view
                         ("candidates", n(kr, "n_tracks") - n(kr, "n_persistent")),
                         ("persistent", n(kr, "n_persistent"))):            # every one so far
            imgui.text(f"{label:<11}{v:>8}")
        imgui.end()

    def _inlier_ui(self) -> None:
        """The "InLiER" window: keyframes, closures, the latest query, and the descriptor the
        images show."""
        imgui, pl = self._imgui, self._pl
        before = self._state()
        imgui.begin("InLiER")
        imgui.text(f"database {len(pl.keyframes)}   closures {len(self._closures)}")
        if self._closures:
            c = self._closures[-1]
            imgui.text(f"last closure {c.query} -> {c.match}   "
                       f"{c.score:.2f} / thr {pl.cfg.inlierpp.closures.threshold:.2f}")
        if self._pr is not None:
            k, i, r, fit = self._pr
            gate = pl.cfg.inlierpp.closures.fit                   # set: the pipeline accepts on the fit, not the ratio
            ok = fit >= gate if gate is not None else r >= pl.cfg.inlierpp.closures.threshold
            imgui.text(f"last query {k} -> {i}   {r:.2f}" + (f"  fit {fit:.2f}" if gate is not None else ""))
            imgui.same_line()
            imgui.text_colored(GREEN if ok else RED, "accepted" if ok else "rejected")
        imgui.separator()
        changed, self._follow_latest = imgui.checkbox("follow latest", self._follow_latest)
        if changed and self._follow_latest and self._built:
            self._select(max(self._built))
        kfs = [k for k in pl.msa.indices if k in self._built]
        if kfs:
            self._kf_pick = min(self._kf_pick, len(kfs) - 1)
            moved, self._kf_pick = imgui.slider_int("keyframe", self._kf_pick, 0, len(kfs) - 1)
            if moved:
                self._follow_latest = False
                self._select(kfs[self._kf_pick])
        b = self._built.get(self._sel)
        if b is not None:
            imgui.text(f"descriptor  k {b.k}")
            imgui.text(f"keypoints {len(b.kp)}   unique tokens {len(np.unique(b.tokens.token_id))}")
        imgui.end()
        # Runs inside spin_once, so a pick made while paused redraws at once.
        if self._state() != before:
            self._draw_pipeline()

    def _msa_ui(self) -> None:
        imgui, pl, w = self._imgui, self._pl, self._window
        imgui.begin("MSA window")
        # Columns as wide as their content, the table no wider than its columns.
        tight = (imgui.TableFlags_Borders | imgui.TableFlags_RowBg | imgui.TableFlags_SizingFixedFit
                 | imgui.TableFlags_NoHostExtendX)
        if w is None:
            imgui.text(f"last update {pl.msa.ms:.2f} ms")
            imgui.text("window filling: no optimisation yet")
            imgui.end()
            return
        imgui.text(f"last update {pl.msa.ms:.2f} ms   last opt. {w.ms:.1f} ms")
        imgui.text(f"optimisations {pl.msa.rmip.optimization_events}   members {len(w.indices)}")
        imgui.text(f"gap bounds [{w.delta_min:.1f}, {w.delta_max:.1f}] m")
        # Straight-line distances, as RMIP measures them: its gap bounds apply between consecutive
        # chosen members.  The first member is the previous pick, which every subset starts from.
        if imgui.begin_table("members", 3, tight):
            for h in ("k", "step (m)", "chosen gap (m)"):
                imgui.table_setup_column(h)
            imgui.table_headers_row()
            P, chosen, last = w.poses[:, :3, 3], set(w.chosen), None
            for i, k in enumerate(w.indices):
                imgui.table_next_row()
                step = "" if i == 0 else f"{np.linalg.norm(P[i] - P[i - 1]):.2f}"
                gap = ""
                if k in chosen:
                    gap = "start" if last is None else f"{np.linalg.norm(P[i] - P[last]):.2f}"
                    last = i
                for cell in (str(k), step, gap):
                    imgui.table_next_column()
                    imgui.text(cell)
            imgui.end_table()
        imgui.separator()
        if not w.subsets:
            imgui.text("no subset passed the gap bounds: RMIP fell back to the window's ends")
            imgui.end()
            return
        imgui.text(f"subsets passing the gap bounds {len(w.subsets)}; best "
                   f"{min(TOP_SUBSETS, len(w.subsets))}")
        if imgui.begin_table("subsets", 5, tight):
            for h in ("#", f"members {w.indices[0]}..{w.indices[-1]}", "RMT", "IPT", "objective"):
                imgui.table_setup_column(h)
            imgui.table_headers_row()
            for rank, i in enumerate(np.argsort(w.objective, kind="stable")[:TOP_SUBSETS], 1):
                members = set(w.subsets[i])
                cells = (str(rank), " ".join("x" if k in members else "." for k in w.indices),
                         f"{w.rmt[i]:.2f}", f"{w.ipt[i]:.2f}", f"{w.objective[i]:.3f}")
                imgui.table_next_row()
                for cell in cells:
                    imgui.table_next_column()
                    imgui.text(cell)
            imgui.end_table()
        imgui.end()


def _poses(seq, source: str) -> np.ndarray:
    """``(len(seq), 4, 4)`` sensor -> world poses: ``gt``, the sequence's own; ``fastlio``, FAST-LIO's
    saved beside a raw HeLiPR sequence (``<Seq>/fast_lio/<Sensor>_poses.npy``); else a ``.npy`` file."""
    if source == "gt":
        return seq.poses
    f = Path(seq.dir).parents[1] / "fast_lio" / f"{Path(seq.dir).name}_poses.npy" if source == "fastlio" \
        else Path(source).expanduser()
    T = np.load(f)
    if T.shape != (len(seq), 4, 4):
        raise ValueError(f"{f}: poses of shape {T.shape} for {len(seq)} scans")
    return T


def main(argv=None) -> None:
    """One robot over ``--frames A-B`` (B inclusive, open end allowed) of a SemanticKITTI-layout
    sequence or a raw HeLiPR ``<Seq>/Deskewed_LiDAR/<Sensor>``, drawn as it runs.  The poses start
    at the first scan's, as a robot's odometry does."""
    from gelifish.io import Sequence

    ap = argparse.ArgumentParser(description="inlierpp live viewer: one robot")
    ap.add_argument("--seq", type=Path, required=True,
                    help="sequence directory (velodyne/, poses.txt), or HeLiPR <Seq>/Deskewed_LiDAR/<Sensor>")
    ap.add_argument("--frames", default="0-", help="A-B, e.g. 0-1700 or 1500-")
    ap.add_argument("--poses", default="fastlio",
                    help="gt | fastlio (HeLiPR: <Seq>/fast_lio/<Sensor>_poses.npy) | a .npy of (n, 4, 4), one per scan")
    ap.add_argument("--config", type=Path, default=None, help="YAML (inlierpp, uplink sections; default: every default)")
    ap.add_argument("--sigma", type=float, default=None,
                    help="track covariance ellipsoids at this many standard deviations")
    a = ap.parse_args(argv)
    lo, _, hi = a.frames.partition("-")
    lo = int(lo or 0)
    seq = Sequence(a.seq)
    pl = Pipeline(load(a.config, sensor=Path(seq.dir).name))
    T = _poses(seq, a.poses)
    gt = seq.poses if a.poses != "gt" and getattr(seq, "has_gt", True) else None   # drawn beside other poses
    seq.poses = np.linalg.inv(T[lo]) @ T
    v = Viewer(pl, sigma=a.sigma, title=f"inlierpp -- {Path(seq.dir).name} {a.frames}")
    for k, P, T_ws, stamp, _lab in seq.frames(lo, int(hi) + 1 if hi else None):
        if len(P) >= 3 and v.on_update(stamp, T_ws, pl.update(P, T_ws, stamp),
                                       None if gt is None else gt[k]) is False:
            return
    v.finish(pl.finish())


if __name__ == "__main__":
    main()
