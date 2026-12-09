"""The live viewer of one robot: ``python -m inlierpp.viz --seq <dir> [--poses <file>] --frames A-B``.

GeLiFiSH's viewer -- the rolling map, the scan with its ground and moving labels, every track,
the ground plane -- with inlierpp on top:

* keyframes on the trajectory, and the loop closures between them, at the given poses (one robot
  has no back end);
* MSA's live window, one pose triad per candidate it is still deciding on.  A candidate it
  rejects leaves the window and its triad goes with it; one it accepts stays as a keyframe;
* one descriptor (the newest, or a keyframe picked in "Descriptor"): its pose triad, and InLiER's
  H / R / A images of its tokens;
* given the ground truth beside other poses (a dataset's sequence run on ``--poses``), its
  trajectory, moved onto the run's first pose, to compare against;
* a scan or keypoints coloured "flat" take the viewer's own paint, picked in the "Display" menu.

A fixed layout around the 3D view, in phi-SLAM's theme:

* the menu bar: every setting in its menus -- "Playback" (the fps cap, close), "Layers"
  (GeLiFiSH's and ours, camera follow), "Display" (covariance, sizes, colours), "Layout" (the
  panels' sizes, the font size) and "Descriptor" (follow the newest or pick a keyframe) -- with
  play / pause and step at its centre, and the scan, time, distance and scan rate (Hz, and
  against the data's own clock) at its right end;
* left, "InLiER": the picked descriptor with its H / R / A images, then the database (every
  keyframe so far), the queries and the closures, the last closure; under them, every recent
  query's best score as a bar, green if it closed a loop, against the threshold;
* left, below it, "Uplink": the stream key and mode, the keyframe messages' count, total, kB per
  km, mean and largest, and the last message's bytes field by field (header -- k, pose, plane,
  base --, tokens, residuals, flips, loops); beside them, every recent message's, as stacked bars;
* left, at the bottom, "GeLiFiSH": the last scan's update time, ground height and labels, scan
  and rolling-map sizes, detections, and active, candidate and persistent tracks;
* the bottom row, "MSA window": the last optimisation's numbers; the window it optimised over,
  as a strip along the path (its members, the ones it chose and the gaps between them); under it,
  the run's keyframe count and mean gap, and each keyframe's gap to the one before over the last
  GAP_SPAN m, against the gap bounds RMIP chose it under;
* at its right end, "Runtime and memory": per pipeline component, its calls, its time in the last
  scan that ran it, and its mean and slowest call; the pipeline's total per scan and the time
  outside it; beside them, its mean per scan split by component against the scan period, and its
  time in each of the last HISTORY scans; the numpy data the pipeline and this viewer hold, each
  one's share as a bar, and the process's resident memory, now and over the run.

:class:`Viewer` subclasses :class:`gelifish.viz.Viewer`: the window, camera, scene anchoring and
the play / pause / step pump are its.  Any driver feeds it one :meth:`Pipeline.update` at a time
(:meth:`Viewer.on_update`), whatever the poses come from; :func:`main` plays a recorded sequence.
pyridescence loads when a :class:`Viewer` is made, not on import.
"""
from __future__ import annotations

import argparse
import bisect
import ctypes
import json
import os
import resource
import time
from collections import deque
from itertools import islice
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from gelifish import viz as _gf_viz
from gelifish.viz import AXIS_LENGTH, AXIS_THICKNESS, COV_MODES, KP_MODES, POINT_MODES
from gelifish.viz import Viewer as _GelifishViewer
from inlier.viz.live import CLOSURE_COLOR, LiveViewer

from inlierpp.config import load
from inlierpp.pipeline import Built, Pipeline
from inlierpp.uplink import Uplink, leb128, parse, stream_key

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
#: Our panel's settings, kept between runs: read on start, written on exit with gelifish's (which
#: stay in its own file).
SETTINGS = (Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
            / "inlierpp" / "viz.json")
_SAVED = ("_show_kfs", "_show_window", "_show_closures", "_show_gt",
          "_left_w", "_inlier_share", "_uplink_share", "_bottom_h", "_runtime_w", "_font_px",
          "_axis_size", "_kf_size", "_traj_size")
_PAINTS = ("_scan_paint", "_kp_paint")
#: Triad colours, x y z: GeLiFiSH's pose triad's.
_AXIS_RGBA = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0.45, 1, 1]], dtype=np.float32)

#: The layout's defaults ("Layout" changes them): the left column's width, px; the shares of it
#: "InLiER" and "Uplink" take, over "GeLiFiSH"; the bottom row's height, and "Runtime and
#: memory"'s width at its right end, px.  And the gap to the window edge and between panels, px.
PANEL_WIDTH = 420
INLIER_SHARE = 0.5
UPLINK_SHARE = 0.25
BOTTOM_HEIGHT = 370
RUNTIME_WIDTH = 1100
GAP = 6
#: Runtime rows, by the component's first word, in pipeline order; how often memory is measured, s.
_ORDER = ("gelifish", "descriptor", "msa", "inlier", "refine", "pipeline", "backend")
MEMORY_EVERY = 1.0
#: The memory walk (:func:`_nbytes`) visits every object the run holds, so it grows with the run: it waits at least
#: this many times its own last duration, which keeps it under 1/MEMORY_SHARE of the time.
MEMORY_SHARE = 50
#: Segments per drawable of a layer that only grows (the trajectories, the closures): a full piece is uploaded once
#: and left, so a scan re-uploads one piece, not the whole run.
SEG_CHUNK = 2000
#: Metres of the run, back from the newest keyframe, the keyframe gap plot shows (the rest: its totals).
GAP_SPAN = 1000.0
#: Memory samples the plot keeps: an hour of them.
MEMORY_HISTORY = 3600
#: Scans the runtime history plot shows.
HISTORY = 300
#: The uplink bars' least top, B (a line at half of it): a message is a few hundred bytes.
MESSAGE_TOP = 1000
#: Smoothing of the scan rate the menu bar shows (an exponential mean's weight on the newest scan),
#: and the longest gap between two scans it counts, s: a longer one is a pause or a step.
RATE_ALPHA = 0.1
RATE_GAP = 1.0
#: ImGuiWindowFlags (pyridescence binds no NoCollapse): panels NoTitleBar | NoResize | NoMove |
#: NoCollapse, plus HorizontalScrollbar for the MSA tables.
_PANEL = 1 | 2 | 4 | 32
_WIDE = _PANEL | 2048


# -- theme -------------------------------------------------------------------

#: phi-SLAM's fonts (columns aligned by spaces take the mono one); the default size, and every size
#: "font size" offers, px: all are loaded at the start, as the atlas uploads once.
FONT = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
MONO_FONT = "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf"
FONT_PX = 16
FONT_SIZES = range(12, 26, 2)
_V2 = ctypes.c_float * 2


class _Style(ctypes.Structure):
    """Dear ImGui's ImGuiStyle as pyridescence 1.1.2 and 1.1.3 build it (1.89.3, docking)."""
    _fields_ = [("alpha", ctypes.c_float), ("disabled_alpha", ctypes.c_float), ("window_padding", _V2),
                ("window_rounding", ctypes.c_float), ("window_border_size", ctypes.c_float),
                ("window_min_size", _V2), ("window_title_align", _V2),
                ("window_menu_button_position", ctypes.c_int), ("child_rounding", ctypes.c_float),
                ("child_border_size", ctypes.c_float), ("popup_rounding", ctypes.c_float),
                ("popup_border_size", ctypes.c_float), ("frame_padding", _V2),
                ("frame_rounding", ctypes.c_float), ("frame_border_size", ctypes.c_float),
                ("item_spacing", _V2), ("item_inner_spacing", _V2), ("cell_padding", _V2),
                ("touch_extra_padding", _V2), ("indent_spacing", ctypes.c_float),
                ("columns_min_spacing", ctypes.c_float), ("scrollbar_size", ctypes.c_float),
                ("scrollbar_rounding", ctypes.c_float), ("grab_min_size", ctypes.c_float),
                ("grab_rounding", ctypes.c_float), ("log_slider_deadzone", ctypes.c_float),
                ("tab_rounding", ctypes.c_float), ("tab_border_size", ctypes.c_float),
                ("tab_min_width_for_close_button", ctypes.c_float),
                ("color_button_position", ctypes.c_int), ("button_text_align", _V2),
                ("selectable_text_align", _V2), ("display_window_padding", _V2),
                ("display_safe_area_padding", _V2), ("mouse_cursor_scale", ctypes.c_float),
                ("anti_aliased_lines", ctypes.c_bool), ("anti_aliased_lines_use_tex", ctypes.c_bool),
                ("anti_aliased_fill", ctypes.c_bool), ("curve_tessellation_tol", ctypes.c_float),
                ("circle_tessellation_max_error", ctypes.c_float), ("colors", (ctypes.c_float * 4) * 55)]


#: phi-SLAM's spacing and rounding (its viewer's ui_layout.hpp).
_STYLE = dict(window_padding=(12, 10), frame_padding=(8, 4), item_spacing=(8, 6),
              item_inner_spacing=(6, 4), cell_padding=(6, 3), indent_spacing=16, scrollbar_size=11,
              grab_min_size=10, window_border_size=0, child_border_size=0, popup_border_size=1,
              frame_border_size=0, tab_border_size=0, window_rounding=8, child_rounding=6,
              frame_rounding=5, popup_rounding=6, scrollbar_rounding=6, grab_rounding=4,
              tab_rounding=5, window_title_align=(0, 0.5), window_menu_button_position=-1)
#: ImGuiCol, in Dear ImGui 1.89.3's (docking) order.
_COL = ("Text TextDisabled WindowBg ChildBg PopupBg Border BorderShadow FrameBg FrameBgHovered "
        "FrameBgActive TitleBg TitleBgActive TitleBgCollapsed MenuBarBg ScrollbarBg ScrollbarGrab "
        "ScrollbarGrabHovered ScrollbarGrabActive CheckMark SliderGrab SliderGrabActive Button "
        "ButtonHovered ButtonActive Header HeaderHovered HeaderActive Separator SeparatorHovered "
        "SeparatorActive ResizeGrip ResizeGripHovered ResizeGripActive Tab TabHovered TabActive "
        "TabUnfocused TabUnfocusedActive DockingPreview DockingEmptyBg PlotLines PlotLinesHovered "
        "PlotHistogram PlotHistogramHovered TableHeaderBg TableBorderStrong TableBorderLight "
        "TableRowBg TableRowBgAlt TextSelectedBg DragDropTarget NavHighlight NavWindowingHighlight "
        "NavWindowingDimBg ModalWindowDimBg").split()
_BAR_BG, _FRAME, _FRAME_HOVERED, _FRAME_ACTIVE = 0x101216, 0x242833, 0x2D3240, 0x363C4C
_LINE, _ACCENT, _ACCENT_HOVERED = 0x2A2E38, 0x4C9AFF, 0x6FAEFF
_SURFACE, _INK, _MUTED, _AXIS = 0x15171C, 0xE4E7EC, 0x878E9A, 0x434956   # WindowBg, Text, TextDisabled
#: The figures' colours: the dataviz reference palette's dark steps (validated on _SURFACE: every
#: adjacent pair >= 11 CVD delta E, >= 3:1 contrast), slots in a fixed order; what is left over in
#: _MUTED, as are queries that closed no loop; those that did in the status good.
_SERIES = (0x338CED, 0xE76624, 0x00A888, 0xD28E05, 0xE24D8B)
_GOOD = 0x0AAC23
_GROUPS = dict(zip(("gelifish", "descriptor", "msa", "inlier"), _SERIES))       # runtime; the rest _MUTED
_FIELDS = dict(zip(("header", "tokens", "residuals", "flips", "loops"), _SERIES))   # uplink
#: phi-SLAM's colours: name -> (0xRRGGBB, alpha); the rest keep Dear ImGui's dark theme.
_COLORS = dict(
    Text=(_INK, 1), TextDisabled=(_MUTED, 1), WindowBg=(_SURFACE, 0.96), ChildBg=(0, 0),
    PopupBg=(0x1B1E25, 0.98), Border=(_LINE, 1), BorderShadow=(0, 0), FrameBg=(_FRAME, 1),
    FrameBgHovered=(_FRAME_HOVERED, 1), FrameBgActive=(_FRAME_ACTIVE, 1), TitleBg=(_BAR_BG, 1),
    TitleBgActive=(_BAR_BG, 1), TitleBgCollapsed=(_BAR_BG, 1), MenuBarBg=(_BAR_BG, 1),
    ScrollbarBg=(0, 0), ScrollbarGrab=(_FRAME_HOVERED, 1), ScrollbarGrabHovered=(_FRAME_ACTIVE, 1),
    ScrollbarGrabActive=(_ACCENT, 1), CheckMark=(_ACCENT, 1), SliderGrab=(_ACCENT, 1),
    SliderGrabActive=(_ACCENT_HOVERED, 1), Button=(_FRAME, 1), ButtonHovered=(_FRAME_HOVERED, 1),
    ButtonActive=(_ACCENT, 0.6), Header=(_FRAME, 1), HeaderHovered=(_FRAME_HOVERED, 1),
    HeaderActive=(_FRAME_ACTIVE, 1), Separator=(_LINE, 1), SeparatorHovered=(_ACCENT, 1),
    SeparatorActive=(_ACCENT_HOVERED, 1), ResizeGrip=(0, 0), ResizeGripHovered=(_ACCENT, 0.5),
    ResizeGripActive=(_ACCENT, 1), Tab=(_BAR_BG, 1), TabHovered=(_FRAME_HOVERED, 1),
    TabActive=(_FRAME, 1), TabUnfocused=(_BAR_BG, 1), TabUnfocusedActive=(0x1D2028, 1),
    DockingPreview=(_ACCENT, 0.4), DockingEmptyBg=(0, 0), TableHeaderBg=(0x1D2028, 1),
    TableBorderStrong=(_LINE, 1), TableBorderLight=(0x22252D, 1), TableRowBg=(0, 0),
    TableRowBgAlt=(0xFFFFFF, 0.03), TextSelectedBg=(_ACCENT, 0.35), NavHighlight=(_ACCENT, 1),
    ModalWindowDimBg=(0, 0.5))
_THEME: Optional[SimpleNamespace] = None


def _theme(imgui) -> Optional[SimpleNamespace]:
    """phi-SLAM's look -- its colours, spacing, rounding and Noto Sans -- and no imgui.ini (the
    layout is fixed); the handle :func:`_font` and :func:`_monospace` take (``fonts`` empty if
    the fonts could not load), or ``None`` if the default look stays.  Call it once the viewer is made, before its first frame: the font atlas uploads then.

    pyridescence's Python binding hands out copies of Dear ImGui's style and IO, so this writes
    the live structs through the extension's exported C++ symbols -- after checking their layout
    field by field against those copies and Dear ImGui's defaults.  Any mismatch (another
    pyridescence build) leaves both untouched."""
    global _THEME
    if _THEME is not None:
        return _THEME
    from pyridescence import _pyridescence
    if not imgui.get_version().startswith("1.89.3"):
        return None
    lib = ctypes.CDLL(_pyridescence.__file__)
    for sym in ("_ZN5ImGui8GetStyleEv", "_ZN5ImGui5GetIOEv",
                "_ZN11ImFontAtlas18AddFontFromFileTTFEPKcfPK12ImFontConfigPKt"):
        getattr(lib, sym).restype = ctypes.c_void_p
    lib._ZN11ImFontAtlas18AddFontFromFileTTFEPKcfPK12ImFontConfigPKt.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]
    lib._ZN5ImGui8PushFontEP6ImFont.argtypes = [ctypes.c_void_p]

    live, copy = _Style.from_address(lib._ZN5ImGui8GetStyleEv()), imgui.get_style()
    for name, _ in _Style._fields_:
        if name == "log_slider_deadzone":           # unbound: Dear ImGui's default
            ok = live.log_slider_deadzone == 4.0
        else:
            ok = np.allclose(np.ravel(getattr(live, name)), np.ravel(getattr(copy, name)))
        if not ok:
            return None
    io = lib._ZN5ImGui5GetIOEv()

    def f32(off: int) -> float:
        return ctypes.c_float.from_address(io + off).value
    # IniSavingRate, MouseDoubleClickTime, KeyRepeatRate, HoverDelayNormal, FontGlobalScale and
    # DisplayFramebufferScale at their defaults: the offsets below are the 1.89.3 layout's.
    if [f32(o) for o in (20, 40, 56, 60, 88, 104, 108)] != np.float32([5, 0.3, 0.05, 0.3, 1, 1, 1]).tolist():
        return None

    for name, v in _STYLE.items():
        setattr(live, name, _V2(*v) if isinstance(v, tuple) else v)
    for name, (rgb, a) in _COLORS.items():
        live.colors[_COL.index(name)][:] = [(rgb >> 16 & 255) / 255, (rgb >> 8 & 255) / 255, (rgb & 255) / 255, a]
    ctypes.c_void_p.from_address(io + 24).value = None                     # IniFilename
    fonts = {}
    atlas = ctypes.c_void_p.from_address(io + 80).value                    # Fonts
    uploaded = atlas is None or ctypes.c_void_p.from_address(atlas + 8).value   # its TexID
    if not uploaded and os.path.exists(FONT) and os.path.exists(MONO_FONT):
        add = lib._ZN11ImFontAtlas18AddFontFromFileTTFEPKcfPK12ImFontConfigPKt
        fonts = {px: (add(atlas, FONT.encode(), px, None, None), add(atlas, MONO_FONT.encode(), px - 1, None, None))
                 for px in FONT_SIZES}
    _THEME = SimpleNamespace(lib=lib, io=io, fonts=fonts, mono=None)
    _font(_THEME, FONT_PX)
    return _THEME


def _font(theme: Optional[SimpleNamespace], px: int) -> None:
    """Draw with the ``px`` fonts from the next frame on, if the theme loaded them."""
    if theme is not None and px in theme.fonts:
        sans, theme.mono = theme.fonts[px]
        ctypes.c_void_p.from_address(theme.io + 96).value = sans            # FontDefault


def _col32(rgb: int, a: float = 1.0) -> int:
    """0xRRGGBB at opacity ``a`` as Dear ImGui's packed colour (ABGR)."""
    return round(255 * a) << 24 | (rgb & 255) << 16 | (rgb & 0xFF00) | rgb >> 16 & 255


@contextmanager
def _monospace(theme: Optional[SimpleNamespace]):
    """Text aligned by spaces, in the theme's fixed-width font (Dear ImGui's own one is already)."""
    if theme is None or theme.mono is None:
        yield
        return
    theme.lib._ZN5ImGui8PushFontEP6ImFont(theme.mono)
    try:
        yield
    finally:
        theme.lib._ZN5ImGui7PopFontEv()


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

    def __init__(self, pipeline: Pipeline, *, sigma: Optional[float] = None, title: str = "inlierpp",
                 live: bool = False) -> None:
        """``live``: the scans come as they happen (a ROS node), so the viewer never holds the run: no pause or
        step, it plays from the first scan, and its fps cap skips draws instead of waiting."""
        super().__init__(pipeline.gf, sigma=sigma, title=title)
        self._live = self._playing = live
        self._theme = _theme(self._imgui)
        self._images: list = []               # (name, texture): the picked descriptor's H / R / A
        self._pl = pipeline
        self._scan_paint = np.array(MPL_BLUE, dtype=np.float32)
        self._kp_paint = self._scan_paint * np.float32([KP_SHADE] * 3 + [1.0])
        ic = pipeline.cfg.inlierpp.inlier.inlier
        self._grid = (ic.N_h, ic.N_r, ic.N_s, ic.N_a)
        # every built candidate is kept (~15 kB each) so any keyframe can be picked;
        # keep keyframes only if a city-scale run makes this matter.
        self._built: Dict[int, Built] = {}
        self._closures: list = []
        # what only grows, as segments in pieces: the sensor's path, GT's (the run's frame), the closures
        self._path, self._gt = _Chunks("pp/traj"), _Chunks("pp/gt")
        self._closure_segs, self._closures_open = _Chunks("pp/closures"), []   # and those not drawable yet
        self._p_last: Optional[np.ndarray] = None                # the last sensor and GT positions
        self._gt_last: Optional[np.ndarray] = None
        self._mem_cost = 0.0                      # the last memory walk's seconds
        self._t_wait = 0.0                        # the window's seconds in this scan: render, pause, fps cap
        self._t_view: Optional[float] = None      # this viewer's seconds for the last scan, the window's waits out
        self._t_views: List[float] = [0.0, 0.0, 0]   # and over the run: sum, peak, count
        self._drawn_at = -1.0                     # live: when the scene was last drawn
        self._align: Optional[np.ndarray] = None                 # GT -> the run's frame
        self._queries: List[Tuple[int, int, float, float]] = []  # per query: k, its best match, ratio, fit
        # per keyframe: k, arc length, gap to the one before and the bounds it was chosen under (m)
        self._kf: List[Tuple[int, float, float, float, float]] = []
        self._kf_p: Optional[np.ndarray] = None   # the last one's position
        self._gap_sum = 0.0                       # their gaps' sum, m
        self._bounds: Dict[int, Tuple[float, float]] = {}   # keyframes chosen, not drawn yet -> their bounds
        self._sel: Optional[int] = None
        self._follow_latest = True
        self._kf_pick = 0
        self._show_kfs = self._show_window = self._show_closures = self._show_gt = True
        self._kf_size, self._traj_size, self._axis_size = KF_SIZE, TRAJ_SIZE, AXIS_SIZE
        self._left_w, self._inlier_share, self._bottom_h = PANEL_WIDTH, INLIER_SHARE, BOTTOM_HEIGHT
        self._rate: Optional[Tuple[float, float]] = None   # mean wall and data seconds per scan
        self._last_at: Optional[Tuple[float, float]] = None  # the last scan's wall clock and stamp
        self._uplink_share, self._runtime_w, self._font_px = UPLINK_SHARE, RUNTIME_WIDTH, FONT_PX
        self._t_prev: Dict[str, Tuple[float, int]] = {}   # the pipeline's timers at the last scan: s, calls
        self._t_last: Dict[str, float] = {}       # per component, its time in the last scan that ran it, s
        self._t_scan = 0.0                        # the pipeline's time in the last scan, s
        self._b_prev: Dict[str, Tuple[float, int]] = {}   # the back end's timers at the last scan: s, calls
        self._b_last: Dict[str, float] = {}       # per back-end component, its time on the last candidate that ran it, s
        self._b_scan = 0.0                        # the back end's time in the results the last scan took, s
        self._hist: deque = deque(maxlen=HISTORY)  # and in the last HISTORY scans, ms
        self._hist_top: Optional[float] = None    # the history plot's top, ms
        self._msg_top = MESSAGE_TOP               # the uplink bars' top, B
        self._mem_w = 200                         # the memory table's width last frame, px
        self._wall_last: Optional[float] = None   # wall seconds from the scan before to the last
        self._mem: List[Tuple[str, Optional[int]]] = []   # (what, bytes), measured every MEMORY_EVERY
        self._mem_at = -MEMORY_EVERY
        self._rss: deque = deque(maxlen=MEMORY_HISTORY)   # (scan, resident bytes) per memory sample
        u = pipeline.cfg.uplink
        self._key = stream_key(u.residual_bits, u.incremental, pipeline.cfg.inlierpp.inlier.inlier)  # Uplink.key's
        self._sizes: List[Tuple[int, int]] = []   # (k, bytes) per uplink message so far
        self._fields: List[List[Tuple[str, int]]] = []  # and its bytes, field by field
        self._axis_at: Optional[float] = None  # the triad size self._axis_drawable was built at
        self._T: Optional[np.ndarray] = None   # the last pose, for the current triad
        self._window = None                   # the Window the MSA panel shows
        # Ours after our defaults; gelifish read its own in its __init__, before these existed.
        self._load_pp_settings()
        if self._font_px not in FONT_SIZES:
            self._font_px = FONT_PX
        _font(self._theme, self._font_px)
        # gelifish registered its panel as "gelifish", on self._ui (ours: the menu bar)
        self._viewer.register_ui_callback("gelifish", self._gf_ui)
        self._viewer.register_ui_callback("viz", self._ui)
        self._viewer.register_ui_callback("inlier", self._inlier_ui)
        self._viewer.register_ui_callback("msa window", self._msa_ui)
        self._viewer.register_ui_callback("uplink", self._uplink_ui)
        self._viewer.register_ui_callback("runtime", self._runtime_ui)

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

    # -- a live driver's ---------------------------------------------------

    def spin(self) -> bool:
        """One frame between updates, so the window answers while no scan comes.  ``False`` once it is closed."""
        return self._viewer.spin_once()

    # -- the stream hooks --------------------------------------------------

    def on_update(self, stamp: float, T_ws: np.ndarray, closures,
                  T_gt: Optional[np.ndarray] = None, payloads: Sequence[bytes] = ()) -> bool:
        """Draw one :meth:`Pipeline.update` (``closures`` is what it returned), with the scan's
        ground-truth pose if the run's poses are not it, and the driver's
        :meth:`Uplink.messages` of it (never made here: a second call would advance the link
        twice).  ``False`` once the window is closed."""
        if self.closed():
            return False
        t0, self._t_wait = time.perf_counter(), 0.0
        T_ws = np.asarray(T_ws, dtype=np.float64)
        self._anchor(T_ws)
        self._T = T_ws
        self._p_last = self._path.extend(self._p_last, T_ws[:3, 3].copy())
        if T_gt is not None:
            if self._align is None:
                self._align = T_ws @ np.linalg.inv(T_gt)
            self._gt_last = self._gt.extend(self._gt_last, (self._align @ T_gt)[:3, 3])
        self._take(closures)
        self._sent(payloads)
        self._tick(stamp)
        self._sample()
        # gelifish draws its own one-pixel trajectory once its list holds two points; ours is
        # drawn instead, so its list keeps only the newest pose (which `follow` still reads).
        self._traj.clear()
        # Last: it renders, and while paused it is where the run waits.
        alive = self.on_frame(self._pl.report, stamp, T_ws)
        self._t_view = time.perf_counter() - t0 - self._t_wait
        v = self._t_views
        v[:] = v[0] + self._t_view, max(v[1], self._t_view), v[2] + 1
        return alive

    def finish(self, closures=(), payloads: Sequence[bytes] = ()) -> None:
        """Draw what :meth:`Pipeline.finish` built and closed, and its uplink payloads, then hold
        the window open."""
        if not self.closed():
            self._take(closures)
            self._sent(payloads)
            self._sample(force=True)
        super().finish()

    def _pump(self) -> None:
        """Render; live, nothing more (gelifish's waits on its pause and fps cap).  The time it takes, render
        and waits, is not counted as this viewer's."""
        t0 = time.perf_counter()
        if self._live:
            self._viewer.spin_once()
        else:
            super()._pump()
        self._t_wait += time.perf_counter() - t0

    def _tick(self, stamp: float) -> None:
        """Fold this scan into the scan rate: wall and data seconds since the last one."""
        now = time.perf_counter()
        self._wall_last = None
        if self._last_at is not None and 0 < now - self._last_at[0] < RATE_GAP:
            self._wall_last = now - self._last_at[0]
            dt = np.array([now - self._last_at[0], stamp - self._last_at[1]])
            self._rate = tuple(dt if self._rate is None else RATE_ALPHA * dt + (1 - RATE_ALPHA) * np.array(self._rate))
        self._last_at = (now, stamp)

    def _sample(self, force: bool = False) -> None:
        """The pipeline's time per component over the last scan; and, at most every
        MEMORY_EVERY s, what it and this viewer hold."""
        tm = self._pl.timers
        self._t_scan = 0.0
        for c, t in tm.total.items():
            t0, n0 = self._t_prev.get(c, (0.0, 0))
            self._t_scan += t - t0
            if tm.calls[c] != n0:
                self._t_last[c] = t - t0
        self._t_prev = {c: (t, tm.calls[c]) for c, t in tm.total.items()}
        bt = self._pl.backend_timers
        self._b_scan = 0.0
        for c, t in bt.total.items():
            t0, n0 = self._b_prev.get(c, (0.0, 0))
            self._b_scan += t - t0
            if bt.calls[c] != n0:
                self._b_last[c] = t - t0
        self._b_prev = {c: (t, bt.calls[c]) for c, t in bt.total.items()}
        if not force:                             # the finish is no scan
            self._hist.append(1000 * self._t_scan)
        if not force and time.perf_counter() - self._mem_at < max(MEMORY_EVERY, MEMORY_SHARE * self._mem_cost):
            return
        self._mem_at = time.perf_counter()
        pl = self._pl
        held = [("keyframes", _nbytes(pl.keyframes)),
                ("poses, planes, ids", _nbytes(pl.T_ws, pl.planes, pl.ids)), ("MSA", _nbytes(pl.msa)),
                ("candidate queue", _nbytes(pl._queue)),
                ("viewer", _nbytes(self._built, self._path.segs, self._gt.segs, self._closure_segs.segs))]
        self._mem_cost = time.perf_counter() - self._mem_at
        rss, peak = _resident()
        if rss is not None:                        # the scan being drawn: on_frame counts it next
            self._rss.append((self._index if force else self._index + 1, rss))
        self._mem = held + [("total held", sum(b for _, b in held)), ("process resident", rss),
                            ("process peak", peak)]

    def _sent(self, payloads: Sequence[bytes]) -> None:
        """Count these uplink payloads; the last one, parsed back, field by field."""
        u = self._pl.cfg.uplink
        for b in payloads:
            m = parse(b, u.residual_bits, u.incremental)
            self._sizes.append((m.k, len(b)))
            body = [("tokens", len(m.tokens)), ("residuals", len(m.res))]
            if u.incremental:
                body.append(("flips", len(m.flips)))
            body.append(("loops", sum(len(leb128([j])) + len(T) for j, T in m.loops)))
            # k, pose, plane and, incremental, the base
            self._fields.append([("header", len(b) - sum(v for _, v in body))] + body)

    def _take(self, closures) -> None:
        """Pick up what the pipeline just built and closed, and redraw our layers."""
        pl = self._pl
        for b in pl.built:
            self._built[b.k] = b
        fit = pl.cfg.inlierpp.closures.fit                   # set: the gate is the fit, not the ratio
        for q in pl.queries:
            if q.verified:
                self._queries.append((q.k, *max(q.verified, key=lambda v: v[1] if fit is None else v[2])))
        self._closures += list(closures)
        T, open_ = pl.T_ws, []
        for c in self._closures_open + list(closures):
            if c.query in T and c.match in T:
                self._closure_segs.segs.append(np.array([T[c.query][:3, 3], T[c.match][:3, 3]]))
            else:
                open_.append(c)
        self._closures_open = open_
        w = pl.msa.window
        if w is not None and w is not self._window:       # one window per update: a second one's bounds are lost
            self._bounds.update(dict.fromkeys(w.chosen[1:], (w.delta_min, w.delta_max)))
        self._window = w
        for (k, T), s in islice(zip(pl.T_ws.items(), pl._db_s), len(self._kf), None):   # keyframe order
            gap = np.nan if self._kf_p is None else float(np.linalg.norm(T[:3, 3] - self._kf_p))
            self._kf.append((k, s, gap, *self._bounds.pop(k, (np.nan, np.nan))))
            self._gap_sum += 0.0 if np.isnan(gap) else gap
            self._kf_p = T[:3, 3]
        if self._follow_latest and pl.built:
            self._select(pl.built[-1].k)
        self._draw_pipeline()

    def _select(self, k: int) -> None:
        if k != self._sel and k in self._built:
            self._sel = k
            self._panels(self._built[k].tokens)

    def _panels(self, tokens) -> None:
        """InLiER's H / R / A images of these tokens, kept for "InLiER" to draw."""
        # shortcut: runs InLiER's private LiveViewer._panels on a stand-in viewer that keeps its
        # textures, rather than Iridescence's floating image window; drop it if InLiER exposes them
        images, real = {}, self._viewer
        self._viewer = SimpleNamespace(update_image=lambda name, tex, scale, order: images.__setitem__(order, (name, tex)))
        try:
            LiveViewer._panels(self, tokens)          # reads _grid and _glk, which this viewer has
        finally:
            self._viewer = real
        self._images = [images[o] for o in sorted(images)]

    # -- drawing -----------------------------------------------------------

    def _draw(self) -> None:
        """gelifish's, with this viewer's flat paints: gelifish reads them as module constants."""
        # shortcut: swaps gelifish's constants around the call; drop it once gelifish's Viewer
        # keeps its flat colours per instance
        if self._skip():
            return
        self._drawn_at = time.perf_counter()
        saved = _gf_viz.SCAN_FLAT, _gf_viz.KP_FLAT
        _gf_viz.SCAN_FLAT, _gf_viz.KP_FLAT = tuple(self._scan_paint), tuple(self._kp_paint)
        try:
            super()._draw()
        finally:
            _gf_viz.SCAN_FLAT, _gf_viz.KP_FLAT = saved

    def _skip(self) -> bool:
        """Live, a draw sooner than the fps cap allows is skipped: the scans keep their own rate, and the next
        draw shows all they brought.  A scan's two draws (ours in :meth:`_take`, then gelifish's) agree."""
        return self._live and self._fps_cap > 0 and time.perf_counter() - self._drawn_at < 1 / self._fps_cap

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
        if self._skip():
            return
        pl, built, T = self._pl, self._built, self._pl.T_ws
        self._path.draw(self, True, MPL_BLUE, self._traj_size)
        self._gt.draw(self, self._show_gt, MPL_PURPLE, self._traj_size)
        self._nodes("pp/kfs", self._show_kfs, [T[k][:3, 3] for k in pl.msa.indices if k in T],
                    MPL_BLUE, self._kf_size)
        win = [k for k in pl.msa.window_indices if k in built]
        self._segments("pp/window", self._show_window,
                       *axes(np.reshape([built[k].T_ws for k in win], (-1, 4, 4)), self._axis_size),
                       self._axis_thickness())
        if self._T is not None:              # gelifish's, redrawn so the size knob acts while paused
            self._triad("cur/pose", self._T)
        self._closure_segs.draw(self, self._show_closures, CLOSURE_COLOR, CLOSURE_THICKNESS)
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

    def _begin(self, name: str, flags: int) -> None:
        """Begin a panel pinned to its slot, headed by its name: "InLiER", "Uplink" and "GeLiFiSH"
        down the left column, under the menu bar; "MSA window" then "Runtime and memory" along the
        bottom, right of them; the 3D view in the rest.  No title bar: pyridescence always passes Dear ImGui a
        ``p_open``, whose close button would do nothing."""
        imgui = self._imgui
        W, H = (int(v) for v in self._viewer.window_size())
        top = int(imgui.get_frame_height()) + GAP             # the main menu bar is a frame high
        col = H - top - 3 * GAP                               # three panels, two gaps between
        a = round(col * self._inlier_share)
        b = round(col * max(0.05, min(self._uplink_share, 0.9 - self._inlier_share)))  # GeLiFiSH keeps 10 %
        L, B, R = self._left_w, self._bottom_h, self._runtime_w
        x, y, w, h = {"InLiER": (GAP, top, L, a),
                      "Uplink": (GAP, top + a + GAP, L, b),
                      "GeLiFiSH": (GAP, top + a + b + 2 * GAP, L, col - a - b),
                      "MSA window": (L + 2 * GAP, H - GAP - B, W - L - R - 4 * GAP, B),
                      "Runtime and memory": (W - GAP - R, H - GAP - B, R, B)}[name]
        imgui.set_next_window_pos(np.array([x, y]), imgui.Cond_Always)
        imgui.set_next_window_size(np.array([w, h]), imgui.Cond_Always)
        imgui.begin(name, True, flags)
        imgui.text_disabled(name)
        imgui.separator()

    def _canvas(self, name: str, w: int, h: int):
        """Room ``w`` x ``h`` at the cursor to draw a figure in, as an invisible button: the draw
        list, its top-left corner, and the mouse's x in it while hovered (else None)."""
        imgui = self._imgui
        x, y = (int(v) for v in imgui.get_cursor_screen_pos())
        imgui.invisible_button(name, _xy(max(w, 1), max(h, 1)))
        mx = int(imgui.get_mouse_pos()[0]) - x if imgui.is_item_hovered() else None
        return imgui.get_window_draw_list(), x, y, mx

    def _swatch(self, rgb: int) -> None:
        """A legend key at the cursor, centred on the text line: the text after it leaves it room."""
        imgui = self._imgui
        x, y = (int(v) for v in imgui.get_cursor_screen_pos())
        h, s = int(imgui.get_text_line_height()), 8
        imgui.get_window_draw_list().add_rect_filled(_xy(x, y + (h - s) // 2), _xy(x + s, y + (h + s) // 2),
                                                     _col32(rgb), 2.0)

    def _icon(self, name: str, shape: str) -> bool:
        """A square button, a frame high, with ``shape`` drawn on it: "play", "pause" or "step"
        (Noto Sans has no such glyphs, and pyridescence binds no triangle: a 3-segment circle is
        one, its first corner pointing right)."""
        imgui = self._imgui
        h = int(imgui.get_frame_height())
        x, y = (int(v) for v in imgui.get_cursor_screen_pos())
        clicked = imgui.invisible_button(name, np.array([h, h]))
        bg = _ACCENT if imgui.is_item_active() else _FRAME_HOVERED if imgui.is_item_hovered() else _FRAME
        dl, ink = imgui.get_window_draw_list(), _col32(0xE4E7EC)
        dl.add_rect_filled(np.array([x, y]), np.array([x + h, y + h]), _col32(bg), 5.0)
        c, r = np.array([x + h // 2, y + h // 2]), h * 0.3
        if shape == "pause":
            for dx in (-r * 0.6, r * 0.25):
                dl.add_rect_filled(np.array([c[0] + dx, c[1] - r]), np.array([c[0] + dx + r * 0.35, c[1] + r]), ink)
        elif shape == "play":
            dl.add_circle_filled(c, r, ink, 3)
        else:                                                 # step: a smaller triangle and a bar
            dl.add_circle_filled(np.array([c[0] - r * 0.3, c[1]]), r * 0.8, ink, 3)
            dl.add_rect_filled(np.array([c[0] + r * 0.5, c[1] - r * 0.8]), np.array([c[0] + r * 0.8, c[1] + r * 0.8]), ink)
        return clicked

    def _ui(self) -> None:
        """The main menu bar: every setting, in its menus -- playback, GeLiFiSH's layers and ours,
        their sizes and colours, the panels' sizes, the descriptor picker -- then play / step at its centre and the
        run's position at its right end."""
        imgui = self._imgui
        before = self._state()
        if imgui.begin_main_menu_bar():
            if imgui.begin_menu("Playback"):
                _, self._fps_cap = imgui.slider_float("draw fps (0 = every scan)" if self._live else "fps (0 = free)",
                                                      self._fps_cap, 0.0, 60.0, "%.0f")
                if imgui.menu_item("Close"):
                    self._viewer.close()
                imgui.end_menu()
            if imgui.begin_menu("Layers"):
                for label, attr in (("buffer", "_show_buffer"), ("scan", "_show_scan"),
                                    ("ground", "_show_ground"), ("ground labels", "_show_ground_labels"),
                                    ("moving" if self._est.cfg.mos.enabled else "moving (mos off)", "_show_moving"),
                                    ("keypoints", "_show_kp"), ("candidates", "_show_candidates"),
                                    ("ellipsoids", "_show_cov")):
                    self._checkbox(label, attr)
                imgui.separator()
                for label, attr in self.TOGGLES:
                    _, v = imgui.checkbox(label, getattr(self, attr))
                    setattr(self, attr, v)
                imgui.separator()
                _, self._follow = imgui.checkbox("follow", self._follow)
                imgui.end_menu()
            if imgui.begin_menu("Display"):
                sld, cmb = self._slider, self._combo
                cmb("covariance", "_cov_mode", COV_MODES)
                sld("sigma", "_sigma", 1.0, 20.0, "%.0f")
                imgui.separator()
                sld("keypoint size", "_kp_size", 0.05, 1.0, "%.2f")
                sld("scan size", "_scan_size", 0.02, 0.3, "%.3f")
                sld("buffer size", "_buffer_size", 0.01, 0.2, "%.3f")
                for label, attr, lo, hi in self.SIZES:
                    _, v = imgui.slider_float(label, getattr(self, attr), lo, hi, "%.2f")
                    setattr(self, attr, v)
                imgui.separator()
                cmb("keypoint color", "_kp_color", KP_MODES)
                cmb("scan color", "_scan_color", POINT_MODES)
                cmb("buffer color", "_buffer_color", POINT_MODES)
                self._dirty |= self._paints(imgui)
                imgui.end_menu()
            if imgui.begin_menu("Layout"):
                _, self._left_w = imgui.slider_int("left column width", self._left_w, 250, 900)
                _, self._inlier_share = imgui.slider_float("InLiER share of it", self._inlier_share, 0.1, 0.8, "%.2f")
                _, self._uplink_share = imgui.slider_float("Uplink share of it", self._uplink_share, 0.05, 0.8, "%.2f")
                _, self._bottom_h = imgui.slider_int("bottom row height", self._bottom_h, 120, 700)
                _, self._runtime_w = imgui.slider_int("runtime panel width", self._runtime_w, 250, 1200)
                if self._theme is not None and self._theme.fonts:
                    sizes = list(FONT_SIZES)
                    moved, i = imgui.combo("font size", sizes.index(self._font_px), [f"{px} px" for px in sizes])
                    if moved:
                        self._font_px = sizes[i]
                        _font(self._theme, self._font_px)
                imgui.end_menu()
            if imgui.begin_menu("Descriptor"):
                changed, self._follow_latest = imgui.checkbox("follow latest", self._follow_latest)
                if changed and self._follow_latest and self._built:
                    self._select(max(self._built))
                kfs = [k for k in self._pl.msa.indices if k in self._built]
                if kfs:
                    self._kf_pick = min(self._kf_pick, len(kfs) - 1)
                    moved, self._kf_pick = imgui.slider_int("keyframe", self._kf_pick, 0, len(kfs) - 1)
                    if moved:
                        self._follow_latest = False
                        self._select(kfs[self._kf_pick])
                imgui.end_menu()
            W = int(self._viewer.window_size()[0])
            imgui.set_cursor_pos_x(max(imgui.get_cursor_pos_x(), W / 2 - imgui.get_frame_height()))
            if self._live:
                imgui.text("live")
            else:
                if self._icon("##play", "pause" if self._playing else "play"):
                    self._playing = not self._playing
                if self._icon("##step", "step"):
                    self._step = True
            s = self._pl.s[-1] if self._pl.s else 0.0
            rate = "paused" if not self._playing else "" if self._rate is None else \
                f"{1 / self._rate[0]:4.1f} Hz  {self._rate[1] / self._rate[0]:.2f}\u00d7 real time"
            with _monospace(self._theme):                     # fixed width: it does not jitter
                status = f"scan {self._index}   t {self._stamp:.3f}   s {s:.1f} m   {rate:<24}"
                imgui.set_cursor_pos_x(max(imgui.get_cursor_pos_x(), W - imgui.calc_text_size(status)[0] - 2 * GAP))
                imgui.text(status)
            imgui.end_main_menu_bar()
        # A knob moved while paused redraws the frame on screen; while playing the next frame does.
        if self._dirty and not self._playing and self._lab is not None:
            self._draw()
        self._dirty = False
        # Runs inside spin_once, so a change made while paused redraws at once.
        if self._state() != before:
            self._draw_pipeline()

    def _gf_ui(self) -> None:
        """The "GeLiFiSH" panel: the last scan's update time, ground, labels and keypoint
        counters."""
        imgui, r = self._imgui, self._report
        self._begin("GeLiFiSH", _PANEL)
        imgui.text(f"update {getattr(r, 'dt_ms', 0.0):.1f} ms   "
                   f"ground z {getattr(r, 'ground_z', 0.0):+.2f} m")
        imgui.text(f"labelled  ground {self._n_labels[0]}   moving {self._n_labels[1]}")
        imgui.text(f"tracks drawn {self._n_drawn[0]}   alive {self._n_drawn[1]}")
        imgui.separator()
        kr = getattr(r, "keypoints", None)

        def n(obj, attr: str) -> int:
            return getattr(obj, attr, 0)
        # Candidates are dropped, never retired, so the live ones are every track not persistent.
        with _monospace(self._theme):
            for label, v in (("scan pts", n(r, "n_points_voxelized")),          # preprocessed
                             ("buffer pts", n(kr, "n_buffer_points")),
                             ("detections", n(kr, "n_detections")),             # this scan
                             ("active", n(kr, "n_active")),                     # tracks in view
                             ("candidates", n(kr, "n_tracks") - n(kr, "n_persistent")),
                             ("persistent", n(kr, "n_persistent"))):            # every one so far
                imgui.text(f"{label:<11}{v:>8}")
        imgui.end()

    def _inlier_ui(self) -> None:
        """The "InLiER" panel: the picked descriptor and its images, as wide as the panel, then
        the database, the closures and the latest query."""
        imgui, pl = self._imgui, self._pl
        self._begin("InLiER", _PANEL)
        b = self._built.get(self._sel)
        if b is not None:
            imgui.text(f"descriptor  k {b.k}" + ("" if self._follow_latest else "   (picked)"))
            imgui.text(f"keypoints {len(b.kp)}   unique tokens {len(np.unique(b.tokens.token_id))}")
        w = int(imgui.get_content_region_avail()[0])
        for name, tex in self._images:
            tw, th = (int(v) for v in tex.size())
            imgui.text(name)
            imgui.image(tex, np.array([w, max(1, round(w * th / tw))]))
        imgui.separator()
        imgui.text(f"database {len(pl.keyframes)}   queries {len(self._queries)}   closures {len(self._closures)}")
        if self._closures:
            c, (name, thr) = self._closures[-1], self._gate()
            imgui.text(f"last closure {c.query} -> {c.match}   {name} {c.score:.2f}, threshold {thr:.2f}")
        if self._queries:
            self._query_bars()
        imgui.end()

    def _gate(self) -> Tuple[str, float]:
        """What the pipeline closes a loop on, and its threshold: the fit if ``closures.fit`` is set,
        else the keypoint inlier ratio."""
        cfg = self._pl.cfg.inlierpp.closures
        return ("inlier ratio", cfg.threshold) if cfg.fit is None else ("fit", cfg.fit)

    def _score(self, q: Tuple[int, int, float, float]) -> Tuple[float, bool]:
        """A query's best score by the gate, and whether it closed a loop (a failed verification
        scores 0)."""
        v = q[2] if self._pl.cfg.inlierpp.closures.fit is None else q[3]
        return v, v >= self._gate()[1]

    def _query_bars(self) -> None:
        """Under the closures: each recent query's best score by the gate as a bar from 0, green if
        it closed a loop, else grey, under the threshold's line; the newest rightmost.  The y axis'
        labels left of it (0, the threshold, the top), the newest query's match and score under
        it; as tall as the panel has room for."""
        imgui = self._imgui
        name, thr = self._gate()
        lh = int(imgui.get_text_line_height())
        if imgui.get_content_region_avail()[1] < imgui.get_text_line_height_with_spacing() + lh + 40:
            imgui.text_disabled("more height (Layout): the query plot")
            return
        scores = [self._score(q) for q in self._queries]
        n_ok = sum(ok for _, ok in scores)
        imgui.text_disabled(f"{name} per query")
        for rgb, label in ((_GOOD, f"accepted {n_ok}"), (_MUTED, f"rejected {len(scores) - n_ok}")):
            imgui.same_line(0, 3 * GAP)
            self._swatch(rgb)
            imgui.text_disabled("    " + label)
        w, h = (int(v) for v in imgui.get_content_region_avail())
        dl, x, y, mx = self._canvas("queries", w, h)
        x0 = x + int(imgui.calc_text_size("0.00")[0]) + GAP   # right of the y axis' labels
        bw, gap = 6, 2                                    # px: a bar, and the surface between two
        n = min(len(scores), max(1, (x + w - x0 + gap) // (bw + gap)))
        shown, sc = self._queries[-n:], scores[-n:]
        top = min(1.0, np.ceil(10 * max(1.25 * thr, max(v for v, _ in sc))) / 10)   # room over the threshold
        y0, y1 = y + h - lh - 3, y + lh // 2              # the baseline (the x labels under it); the top

        def Y(v: float) -> int:
            return y0 - round((y0 - y1) * min(v / top, 1.0))

        def ylabel(v: float, text: str) -> None:
            tw = int(imgui.calc_text_size(text)[0])
            dl.add_text(_xy(x0 - GAP - tw, Y(v) - lh // 2), _col32(_MUTED), text)
        dl.add_line(_xy(x0, y1), _xy(x + w, y1), _col32(_LINE))
        dl.add_line(_xy(x0, y0), _xy(x + w, y0), _col32(_AXIS))
        ylabel(0, "0")
        ylabel(thr, f"{thr:.2f}")
        if Y(thr) - y1 >= lh:                             # else it would sit on the threshold's
            ylabel(top, f"{top:.1f}")
        for j, (v, ok) in enumerate(sc):                  # a failed verification: a 2 px stub
            bx = x + w - (n - j) * (bw + gap) + gap
            dl.add_rect_filled(_xy(bx, min(Y(v), y0 - 2)), _xy(bx + bw, y0), _col32(_GOOD if ok else _MUTED),
                               3.0, 16 | 32)              # the top end rounded, square at the baseline
        dl.add_line(_xy(x0, Y(thr)), _xy(x + w, Y(thr)), _col32(_INK))   # the threshold, over the bars
        k, i, _, _ = shown[-1]
        last = f"last {k} -> {i}   {sc[-1][0]:.2f}"     # the rest: each bar's tooltip
        dl.add_text(_xy(x + w - int(imgui.calc_text_size(last)[0]), y0 + 2), _col32(_MUTED), last)
        if mx is not None:
            j = n - 1 - (w - 1 - mx) // (bw + gap)
            if 0 <= j < n:
                k, i, r, fit = shown[j]
                v, ok = sc[j]
                lines = [f"query {k} -> {i}", f"inlier ratio {r:.3f}"]
                if self._pl.cfg.inlierpp.closures.fit is not None:
                    lines.append(f"fit {fit:.3f}")
                lines.append("accepted" if ok else "verification failed" if v == 0 else "rejected")
                imgui.set_tooltip("\n".join(lines))

    def _msa_ui(self) -> None:
        """The "MSA window" row: the last optimisation's numbers; its window as a strip; under it,
        the keyframes' totals and their recent gaps."""
        imgui, pl, w = self._imgui, self._pl, self._window
        self._begin("MSA window", _WIDE)
        if w is None:
            imgui.text("window filling: no optimisation yet")
            imgui.end()
            return
        imgui.text(f"optimisations {pl.msa.events}   last {w.ms:.1f} ms")
        imgui.text(f"gap bounds [{w.delta_min:.1f}, {w.delta_max:.1f}] m   "
                   + (f"{len(w.subsets)} subsets passed them" if w.subsets
                      else "none passed: RMIP took the ends"))
        self._strip(int(imgui.get_content_region_avail()[0]))
        self._gaps_plot(int(imgui.get_content_region_avail()[0]))
        imgui.end()

    def _strip(self, w: int) -> None:
        """The last window along the path (its steps straight-line, as RMIP measures them): a tick
        per member, a dot per chosen one with its scan under it -- a ring, the previous pick, the
        window's first --, and each gap between chosen ones over it.  Hovering a member: its
        distances; over a chosen one, the members its gap bounds allowed next, shaded."""
        imgui, win = self._imgui, self._window
        lh = int(imgui.get_text_line_height())
        P = win.poses[:, :3, 3]
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        dl, x, y, mx = self._canvas("strip", w, 2 * lh + 14)
        pad = int(imgui.calc_text_size("00000")[0]) // 2

        def X(d: float) -> int:
            return x + pad + round((w - 2 * pad) * d / (cum[-1] or 1.0))

        def label(cx: int, ty: int, text: str, rgb: int) -> None:   # centred, inside the strip
            tw = int(imgui.calc_text_size(text)[0])
            dl.add_text(_xy(min(max(cx - tw // 2, x), x + w - tw), ty), _col32(rgb), text)
        ya = y + lh + 7                                   # the axis, between the two rows of labels
        pos = {k: i for i, k in enumerate(win.indices)}
        ci = [pos[k] for k in win.chosen if k in pos]
        j = None if mx is None else int(np.argmin(np.abs(np.array([X(c) for c in cum]) - x - mx)))
        if j is not None and j in ci:                    # the members its bounds allowed next
            d = np.linalg.norm(P - P[j], axis=1)
            ok = [m for m in range(j + 1, len(P)) if win.delta_min <= d[m] <= win.delta_max]
            if ok:
                dl.add_rect_filled(_xy(X(cum[ok[0]]) - 5, ya - 9), _xy(X(cum[ok[-1]]) + 5, ya + 9),
                                   _col32(_SERIES[0], 0.25), 4.0)
        dl.add_line(_xy(X(0), ya), _xy(X(cum[-1]), ya), _col32(_AXIS))
        for c in cum:
            dl.add_line(_xy(X(c), ya - 4), _xy(X(c), ya + 4), _col32(_MUTED))
        for a, b in zip(ci, ci[1:]):
            dl.add_line(_xy(X(cum[a]), ya), _xy(X(cum[b]), ya), _col32(_SERIES[0]), 2.0)
            label((X(cum[a]) + X(cum[b])) // 2, y, f"{np.linalg.norm(P[b] - P[a]):.2f} m", _INK)
        for n, i in enumerate(ci):
            c = _xy(X(cum[i]), ya)
            dl.add_circle_filled(c, 6, _col32(_SURFACE))
            if n == 0:
                dl.add_circle(c, 3.5, _col32(_SERIES[0]), 0, 2.0)
            else:
                dl.add_circle_filled(c, 4, _col32(_SERIES[0]))
            label(int(c[0]), ya + 8, str(win.indices[i]), _INK)
        if len(P) - 1 not in ci:
            label(X(cum[-1]), ya + 8, str(win.indices[-1]), _MUTED)
        if j is not None:
            what = ["previous pick"] if ci and j == ci[0] else ["chosen"] if j in ci else []
            prev = [i for i in ci if i < j]
            imgui.set_tooltip("\n".join([f"member {win.indices[j]}", *what,
                                         f"{cum[j]:.2f} m into the window ({cum[-1]:.2f} m)"]
                                        + ([f"step {cum[j] - cum[j - 1]:.2f} m"] if j else [])
                                        + ([f"{np.linalg.norm(P[j] - P[prev[-1]]):.2f} m from {win.indices[prev[-1]]}, "
                                            f"the chosen one before"] if prev else [])))

    def _gaps_plot(self, w: int) -> None:
        """Under the strip: the run's keyframes, how far apart on average; then, over its last
        GAP_SPAN m, each one's straight-line gap to the one before, against the gap bounds of the
        window that chose it (RMIP adapts them); gridlines a metre apart; as tall as the panel has
        room for."""
        imgui, n = self._imgui, len(self._kf)
        if n < 3:
            return
        km = self._kf[-1][1] - self._kf[0][1]
        imgui.text(f"keyframes {n} over {km / 1000:.2f} km   mean gap {self._gap_sum / (n - 1):.2f} m")
        whole = km <= GAP_SPAN
        imgui.text_disabled("keyframe gap (m), " + ("over the run" if whole else f"the last {GAP_SPAN / 1000:g} km")
                            + ", bounds grey")
        h = int(imgui.get_content_region_avail()[1])
        lh = int(imgui.get_text_line_height())
        if h < 2 * lh + 30:
            return
        first = max(1, bisect.bisect_left(self._kf, self._kf[-1][1] - GAP_SPAN, key=lambda t: t[1]))
        k, s, g, lo, hi = (np.array(v) for v in zip(*self._kf[first:]))   # the first keyframe has no gap
        dl, x, y, mx = self._canvas("gaps", w, h)
        x0 = x + int(imgui.calc_text_size("00")[0]) + GAP    # right of the y axis' labels
        y0, y1 = y + h - lh - 3, y + lh // 2              # the baseline (the x labels under it); the top
        top = float(np.ceil(1.05 * np.nanmax([g.max(), np.nanmax(hi, initial=0.0)])))
        step = 1 if top <= 6 else int(np.ceil(top / 5))

        def Y(v):
            return np.round(y0 - (y0 - y1) * np.asarray(v) / top).astype(int)
        for v in range(0, int(top) + 1, step):
            dl.add_line(_xy(x0, Y(v)), _xy(x + w, Y(v)), _col32(_AXIS if v == 0 else _LINE))
            tw = int(imgui.calc_text_size(str(v))[0])
            dl.add_text(_xy(x0 - GAP - tw, Y(v) - lh // 2), _col32(_MUTED), str(v))
        px = np.round(x0 + (x + w - 1 - x0) * (s - s[0]) / ((s[-1] - s[0]) or 1.0)).astype(int)
        if len(px) > w:                                   # more keyframes than pixels: per column, its range
            starts = np.r_[0, np.flatnonzero(np.diff(px)) + 1]
            cols = [(px[starts], np.fmax.reduceat(hi, starts), np.fmax.reduceat(hi, starts), _MUTED),
                    (px[starts], np.fmin.reduceat(lo, starts), np.fmin.reduceat(lo, starts), _MUTED),
                    (px[starts], np.minimum.reduceat(g, starts), np.maximum.reduceat(g, starts), _SERIES[0])]
            for c, a_, b_, rgb in cols:
                for cx, ya, yb in zip(c, Y(a_), Y(b_)):
                    if ya >= 0:                           # a bound unknown: nan, drawn nowhere
                        dl.add_line(_xy(cx, yb), _xy(cx, ya + 1), _col32(rgb), 1.0)
        else:
            for v, rgb, t in ((hi, _MUTED, 1.0), (lo, _MUTED, 1.0), (g, _SERIES[0], 2.0)):
                Yv = Y(np.nan_to_num(v, nan=-1e9))
                for i in range(len(px) - 1):
                    if np.isfinite(v[i]) and np.isfinite(v[i + 1]):
                        dl.add_line(_xy(px[i], Yv[i]), _xy(px[i + 1], Yv[i + 1]), _col32(rgb), t)
        def at(v: float) -> str:
            return f"{v:.0f} m" if s[-1] < 1000 else f"{v / 1000:.2f} km"
        right = at(s[-1])
        dl.add_text(_xy(x0, y0 + 2), _col32(_MUTED), at(s[0]))
        dl.add_text(_xy(x + w - int(imgui.calc_text_size(right)[0]), y0 + 2), _col32(_MUTED), right)
        if mx is not None and x + mx >= x0:
            i = int(np.argmin(np.abs(px - x - mx)))
            dl.add_line(_xy(px[i], y1), _xy(px[i], y0), _col32(_MUTED))
            imgui.set_tooltip(f"keyframe {k[i]}   at {s[i]:.1f} m\ngap {g[i]:.2f} m to the one before"
                              + (f"\nbounds [{lo[i]:.2f}, {hi[i]:.2f}] m" if np.isfinite(hi[i]) else ""))

    def _uplink_ui(self) -> None:
        """The "Uplink" panel: the stream key, and the keyframe messages' sizes -- every one so
        far, and the last one field by field."""
        imgui, u = self._imgui, self._pl.cfg.uplink
        self._begin("Uplink", _PANEL)
        imgui.text(f"key {self._key:08x}   {'incremental' if u.incremental else 'full'}, "
                   f"{u.residual_bits}-bit residuals")
        total, s = sum(n for _, n in self._sizes), (self._pl.s[-1] if self._pl.s else 0.0)
        imgui.text(f"messages {len(self._sizes)}   total {total / 1000:.1f} kB"
                   + (f"   {total / s:.0f} kB/km" if s > 0 else ""))     # B/m = kB/km
        if self._sizes:
            k, n = max(self._sizes, key=lambda kn: kn[1])
            imgui.text(f"mean {total / len(self._sizes):.0f} B   max {n} B (k {k})")
            imgui.spacing()
            k, n = self._sizes[-1]
            with _monospace(self._theme):
                imgui.begin_group()
                imgui.text(f"{'last  k ' + str(k):<14}{n:>6} B")
                for label, v in self._fields[-1]:
                    self._swatch(_FIELDS[label])           # the key to the bars beside
                    imgui.text(f"  {label:<12}{v:>6}")
                imgui.end_group()
            h = int(imgui.get_item_rect_size()[1])
            imgui.same_line(0, 3 * GAP)
            self._message_bars(int(imgui.get_content_region_avail()[0]), h)
        imgui.end()

    def _message_bars(self, w: int, h: int) -> None:
        """Each recent uplink message's bytes, stacked field by field from the header up, the
        newest rightmost, as many as fit in ``w``; a line at half the top, labelled."""
        imgui = self._imgui
        bw, gap = 6, 2                                    # px: a bar, and the surface between two
        n = min(len(self._sizes), max(1, (w + gap) // (bw + gap)))
        # At least MESSAGE_TOP; above it grown at once, shrunk only once it fits a quarter under (no flicker).
        need = max(b for _, b in self._sizes[-n:])
        if need > self._msg_top or (self._msg_top > MESSAGE_TOP and _nice(1.25 * need) < self._msg_top):
            self._msg_top = max(MESSAGE_TOP, _nice(need if need > self._msg_top else 1.25 * need))
        top = self._msg_top
        dl, x, y, mx = self._canvas("messages", w, h)
        lh = int(imgui.get_text_line_height())
        y0, H = y + h - 1, h - lh - 3                     # the baseline; the bars' height, under the top's label
        dl.add_text(_xy(x, y), _col32(_MUTED), f"{top:g} B")
        dl.add_line(_xy(x, y0 - H), _xy(x + w, y0 - H), _col32(_LINE))
        dl.add_line(_xy(x, y0 - H // 2), _xy(x + w, y0 - H // 2), _col32(_LINE))
        dl.add_text(_xy(x, y0 - H // 2 - lh), _col32(_MUTED), f"{top / 2:g} B")   # over the half line, under the bars
        dl.add_line(_xy(x, y0), _xy(x + w, y0), _col32(_AXIS))
        for j, fields in enumerate(self._fields[-n:]):
            bx = x + w - (n - j) * (bw + gap) + gap
            segs = [(f, v) for f, v in fields if v]
            yb, c = y0, 0
            for i, (f, v) in enumerate(segs):
                c += v
                yt = y0 - round(H * c / top)
                last = i == len(segs) - 1                 # its top end rounded, square at the baseline
                dl.add_rect_filled(_xy(bx, yt), _xy(bx + bw, yb - (i > 0)), _col32(_FIELDS[f]),
                                   3.0 if last else 0.0, 16 | 32 if last else 0)
                yb = yt
        if mx is not None:
            j = n - 1 - (w - 1 - mx) // (bw + gap)
            if 0 <= j < n:
                k, b = self._sizes[-n:][j]
                imgui.set_tooltip(f"k {k}   {b} B\n" + "\n".join(f"{f}  {v} B" for f, v in self._fields[-n:][j]))

    def _runtime_ui(self) -> None:
        """The "Runtime and memory" panel: per component -- the pipeline's :class:`Timers`, but for
        gelifish's and the pipeline's own overhead -- its calls, its time in the last scan that ran
        it, and its mean and slowest call -- the back end's components (its own process) among them; the total per scan of
        both (overhead included); this viewer's own time per
        scan (building what it draws, the window's render and waits out); and the wall time between scans outside both
        (the driver reading the scan and encoding the uplink, the window rendering).  Then what
        the pipeline and this viewer hold, each one's share as a bar, and the process's resident
        memory; the plots of both beside their tables, in what width is left, halved."""
        imgui, tm = self._imgui, self._pl.timers
        self._begin("Runtime and memory", _WIDE)
        tight = (imgui.TableFlags_Borders | imgui.TableFlags_RowBg | imgui.TableFlags_SizingFixedFit
                 | imgui.TableFlags_NoHostExtendX)
        scans = tm.calls.get("pipeline", 0)                      # updates (and the finish)

        def ms(v) -> str:
            return "" if v is None else f"{1000 * v:6.2f}"         # 3 digits always: columns hold still
        with _monospace(self._theme):
            imgui.begin_group()
            if imgui.begin_table("runtime", 5, tight):
                for h in ("component (ms)", "calls", "last", "mean", "peak"):
                    imgui.table_setup_column(h)
                imgui.table_headers_row()
                # the scan loop's components and the back end's (its own process: msa, inlier, refine), one list;
                # gelifish's, the pipeline's and the back end's own time, outside their named parts, is in the total only
                bt = self._pl.backend_timers
                comp = [(c, tm, self._t_last) for c in tm.total]
                comp += [(c, bt, self._b_last) for c in bt.total if c not in tm.total]
                comp.sort(key=lambda r: (_ORDER.index(r[0].split(".")[0]) if r[0].split(".")[0] in _ORDER
                                         else len(_ORDER), r[0]))
                rows = [(c, str(t.calls[c]), last.get(c), t.total[c] / t.calls[c], t.peak[c])
                        for c, t, last in comp if c not in ("gelifish", "pipeline", "backend")]
                rows.append(("total per scan", str(scans), self._t_scan + self._b_scan,
                             (sum(tm.total.values()) + sum(bt.total.values())) / max(scans, 1), None))
                v = self._t_views
                if v[2]:                                 # this viewer, the window's render and waits out
                    rows.append(("viewer", str(v[2]), self._t_view, v[0] / v[2], v[1]))
                if self._wall_last is not None:
                    rows.append(("outside both", "", max(self._wall_last - self._t_scan - (self._t_view or 0.0), 0.0),
                                 None, None))
                for row in rows:
                    imgui.table_next_row()
                    imgui.table_next_column()
                    if row[0] in tm.total or row[0] in bt.total:   # the key to the budget bar
                        self._swatch(_GROUPS.get(row[0].split(".")[0], _MUTED))
                    imgui.text("  " + row[0])
                    for cell in (row[1], *map(ms, row[2:])):
                        imgui.table_next_column()
                        imgui.text(cell)
                imgui.end_table()
            imgui.end_group()
        imgui.same_line(0, 4 * GAP)
        # what is left beside the two tables, halved: the time plots, then the memory plot
        w = (int(imgui.get_content_region_avail()[0]) - self._mem_w - 8 * GAP) // 2
        if w >= 120:
            imgui.begin_group()
            self._budget(w)
            imgui.end_group()
            imgui.same_line(0, 4 * GAP)
        with _monospace(self._theme):
            imgui.begin_group()
            if imgui.begin_table("memory", 3, tight):
                for h in ("held (numpy)", "MB", "share"):
                    imgui.table_setup_column(h)
                imgui.table_headers_row()
                lh = int(imgui.get_text_line_height())
                held = len(self._mem) - 3                    # then the total held, resident, peak
                total = max(self._mem[held][1], 1) if self._mem else 1
                for n, (label, b) in enumerate(self._mem):
                    imgui.table_next_row()
                    imgui.table_next_column()
                    imgui.text(label)
                    imgui.table_next_column()
                    imgui.text("" if b is None else f"{b / 1e6:.1f}")
                    imgui.table_next_column()
                    if n < held:                             # of the total held, from the left
                        dl, x, y, mx = self._canvas(f"held {n}", 60, lh)
                        if b:
                            dl.add_rect_filled(_xy(x, y + lh // 2 - 4), _xy(x + max(2, round(60 * b / total)), y + lh // 2 + 4),
                                               _col32(_MUTED), 4.0, 32 | 128)
                        if mx is not None:
                            imgui.set_tooltip(f"{label}: {b / 1e6:.2f} MB, {100 * b / total:.0f} % of the numpy data held")
                imgui.end_table()
            imgui.text_disabled("C++ (GeLiFiSH's map): resident only")
            imgui.text_disabled("back end (MSA, database): own process")
            if w < 120:
                imgui.text_disabled("wider (Layout): the plots")
            imgui.end_group()
        self._mem_w = int(imgui.get_item_rect_size()[0])
        if w >= 120:
            imgui.same_line(0, 4 * GAP)
            imgui.begin_group()
            self._memory_plot(w)
            imgui.end_group()
        imgui.end()

    def _memory_plot(self, w: int) -> None:
        """Right of the memory table: the process's resident memory at each sample (every
        MEMORY_EVERY s), the y axis from its lowest to its highest -- the point is whether it
        grows --, labelled at both, the first and last sample's scan under it."""
        imgui = self._imgui
        imgui.text_disabled("resident memory (MB)")
        lh = int(imgui.get_text_line_height())
        h = int(imgui.get_content_region_avail()[1])
        if len(self._rss) < 2 or h < 2 * lh + 30:
            return
        k, mb = (np.array(v) for v in zip(*self._rss))
        mb = mb / 1e6
        if len(mb) > w:                                   # memory moves slowly: every so many samples
            pick = np.linspace(0, len(mb) - 1, w).astype(int)
            k, mb = k[pick], mb[pick]
        dl, x, y, mx = self._canvas("memory", w, h)
        x0 = x + int(imgui.calc_text_size("0000")[0]) + GAP   # right of the y axis' labels
        y0, y1 = y + h - lh - 3, y + lh // 2              # the bottom (the scans under it); the top
        lo, hi = float(mb.min()), float(mb.max())
        pad = max(0.1 * (hi - lo), 1.0)                   # MB: the extremes clear of the edges

        def Y(v: float) -> int:
            return y0 - round((y0 - y1) * (v - lo + pad) / (hi - lo + 2 * pad))
        dl.add_line(_xy(x0, y0), _xy(x + w, y0), _col32(_AXIS))
        for v in ((lo, hi) if Y(lo) - Y(hi) >= lh else (hi,)):   # one label if they would touch
            dl.add_line(_xy(x0, Y(v)), _xy(x + w, Y(v)), _col32(_LINE))
            text = f"{v:.0f}"
            dl.add_text(_xy(x0 - GAP - int(imgui.calc_text_size(text)[0]), Y(v) - lh // 2), _col32(_MUTED), text)
        step = (x + w - 1 - x0) / (len(mb) - 1)
        pts = [_xy(round(x0 + i * step), Y(v)) for i, v in enumerate(mb)]
        for a, b in zip(pts, pts[1:]):
            dl.add_line(a, b, _col32(_INK), 2.0)
        last = f"{k[-1]}"
        dl.add_text(_xy(x0, y0 + 2), _col32(_MUTED), f"scan {k[0]}")
        dl.add_text(_xy(x + w - int(imgui.calc_text_size(last)[0]), y0 + 2), _col32(_MUTED), last)
        if mx is not None and x + mx >= x0:
            i = min(round((x + mx - x0) / step), len(mb) - 1)
            dl.add_line(_xy(pts[i][0], y1), _xy(pts[i][0], y0), _col32(_MUTED))
            imgui.set_tooltip(f"scan {k[i]}   {mb[i]:.1f} MB\n{mb[i] - mb[0]:+.1f} MB since scan {k[0]}")

    def _budget(self, w: int) -> None:
        """Beside the runtime table: the pipeline's mean time per scan, the back end's included, split by component
        (the table's keys), on a track as long as the scan period (the data's own); under it, its time
        in each of the last HISTORY scans (fewer: as wide), the period a line across, the y axis in
        ms left of it, the first and last scan's index under it."""
        imgui, tm = self._imgui, self._pl.timers
        scans = max(tm.calls.get("pipeline", 0), 1)
        parts = dict.fromkeys((*_GROUPS, "other"), 0.0)   # ms per scan; "other": refine, the pipeline's own
        for c, t in [*tm.total.items(), *self._pl.backend_timers.total.items()]:   # the back end's too
            parts[c.split(".")[0] if c.split(".")[0] in _GROUPS else "other"] += 1000 * t / scans
        total = sum(parts.values())
        period = 1000 * self._rate[1] if self._rate is not None and self._rate[1] > 0 else None
        imgui.text(f"{total:.1f}" + (f" of {period:.0f}" if period else "") + " ms per scan")   # narrow: the memory table is beside
        dl, x, y, mx = self._canvas("budget", w, 16)
        scale = max(total, period or 0.0) or 1.0
        dl.add_rect_filled(_xy(x, y + 4), _xy(x + w, y + 12), _col32(_FRAME), 4.0)   # the track
        shown = [(g, v, w * v / scale) for g, v in parts.items() if w * v / scale >= 1]
        x0, hit = float(x), None
        for j, (g, v, dx) in enumerate(shown):
            ends = (16 | 64 if j == 0 else 0) | (32 | 128 if j == len(shown) - 1 else 0)   # the bar's ends round
            dl.add_rect_filled(_xy(x0, y + 4), _xy(x0 + dx - 2 * (j < len(shown) - 1), y + 12),
                               _col32(_GROUPS.get(g, _MUTED)), 4.0, ends or 256)      # 256: no corner
            if mx is not None and x0 <= x + mx < x0 + dx:
                hit = f"{g}   {v:.2f} ms per scan, {100 * v / total:.0f} %"
            x0 += dx
        if period:
            px = x + round(w * period / scale) - 1
            dl.add_line(_xy(px, y), _xy(px, y + 16), _col32(_INK))
            if hit is None and mx is not None:
                hit = f"scan period {period:.0f} ms   {period - total:+.0f} ms to spare"
        if hit:
            imgui.set_tooltip(hit)
        imgui.spacing()
        imgui.text_disabled("pipeline time per scan (ms)")
        lh = int(imgui.get_text_line_height())
        if period:                                         # the period line's key, out of the data's way
            x, y = (int(v) for v in imgui.get_cursor_screen_pos())
            imgui.dummy(_xy(14, lh))
            imgui.get_window_draw_list().add_line(_xy(x, y + lh // 2), _xy(x + 14, y + lh // 2), _col32(_MUTED))
            imgui.same_line(0, 4)
            imgui.text_disabled("the scan period")
        h = int(imgui.get_content_region_avail()[1])
        if h < 2 * lh + 30 or not self._hist:
            return
        dl, x, y, mx = self._canvas("history", w, h)
        x0 = x + int(imgui.calc_text_size("000")[0]) + GAP   # right of the y axis' labels
        y0, y1 = y + h - lh - 3, y + lh // 2              # the baseline (the scans under it); the top
        # Grown at once, shrunk only once it fits a quarter under: the period wobbles about a round 100 ms, and a
        # top recomputed each frame would flicker between 100 and 200.
        need = max(max(self._hist), period or 0.0, 1.0)
        if self._hist_top is None or need > self._hist_top or _nice(1.25 * need) < self._hist_top:
            self._hist_top = _nice(need if self._hist_top is None or need > self._hist_top else 1.25 * need)
        top = self._hist_top

        def Y(v: float) -> int:
            return y0 - round((y0 - y1) * min(v / top, 1.0))

        def ylabel(v: float) -> None:
            text = f"{v:.0f}"
            dl.add_text(_xy(x0 - GAP - int(imgui.calc_text_size(text)[0]), Y(v) - lh // 2), _col32(_MUTED), text)
        dl.add_line(_xy(x0, Y(top)), _xy(x + w, Y(top)), _col32(_LINE))
        dl.add_line(_xy(x0, Y(0)), _xy(x + w, Y(0)), _col32(_AXIS))
        ylabel(0)
        ylabel(top)
        if period:
            dl.add_line(_xy(x0, Y(period)), _xy(x + w, Y(period)), _col32(_MUTED))
            if Y(period) - Y(top) >= lh and Y(0) - Y(period) >= lh:   # else on the top's or 0's
                ylabel(period)
        n = len(self._hist)                               # up to HISTORY, as wide as the plot
        step = (x + w - 1 - x0) / max(n - 1, 1)
        pts = [_xy(round(x0 + i * step), Y(v)) for i, v in enumerate(self._hist)]
        for a, b in zip(pts, pts[1:]):
            dl.add_line(a, b, _col32(_INK), 2.0)
        first, last = f"scan {self._index - n + 1}", f"{self._index}"
        dl.add_text(_xy(x0, y0 + 2), _col32(_MUTED), first)
        dl.add_text(_xy(x + w - int(imgui.calc_text_size(last)[0]), y0 + 2), _col32(_MUTED), last)
        if mx is not None and x + mx >= x0:
            i = min(round((x + mx - x0) / step), n - 1)
            dl.add_line(_xy(pts[i][0], y1), _xy(pts[i][0], y0), _col32(_MUTED))
            imgui.set_tooltip(f"scan {self._index - (n - 1 - i)}   {self._hist[i]:.1f} ms"
                              + (f"\n{100 * self._hist[i] / period:.0f} % of the scan period" if period else ""))

class _Chunks:
    """A layer of segments that only grows -- a path, the closures -- drawn as ``name/0``, ``name/1``, ... of
    SEG_CHUNK segments each.  A draw uploads only the pieces with segments not drawn yet: the open one, and once a
    piece just filled; a full piece is never uploaded again until a knob (shown, colour, thickness) changes."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.segs: List[np.ndarray] = []       # (2, 3) world-frame segments, in order
        self.drawn = 0                         # how many of them are on screen
        self.key = None                        # the knobs they were drawn with

    def extend(self, last: Optional[np.ndarray], p: np.ndarray) -> np.ndarray:
        """Continue the path from ``last`` (None: it starts here) to ``p``; returns ``p``, the new last point."""
        if last is not None:
            self.segs.append(np.array([last, p]))
        return p

    def draw(self, viewer: "Viewer", show: bool, rgba, thickness: float) -> None:
        key = (show, tuple(rgba), thickness)
        if key != self.key:                    # every piece again, under the new knobs
            for i in range(-(-self.drawn // SEG_CHUNK)):
                viewer._viewer.remove_drawable(f"{self.name}/{i}")
            self.drawn, self.key = 0, key
        if not show:
            return
        n = len(self.segs)
        while self.drawn < n:
            i = self.drawn // SEG_CHUNK
            hi = min(n, (i + 1) * SEG_CHUNK)
            viewer._segments(f"{self.name}/{i}", True, self.segs[i * SEG_CHUNK:hi], rgba, thickness)
            self.drawn = hi


def _xy(x: float, y: float) -> np.ndarray:
    return np.array([x, y])


def _nice(v: float) -> float:
    """1, 2 or 5 times a power of ten, the least at least ``v`` (> 0): a figure's top."""
    e = 10.0 ** np.floor(np.log10(v))
    return next(m * e for m in (1, 2, 5, 10) if m * e >= v * (1 - 1e-9))


def _nbytes(*roots) -> int:
    """Bytes of the numpy arrays reachable from ``roots`` through containers and object fields,
    each counted once.  What C++ holds behind a binding is not reachable."""
    seen, stack, n = set(), list(roots), 0
    while stack:
        o = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, np.ndarray):
            n += o.nbytes
        elif isinstance(o, dict):
            stack.extend(o.values())
        elif isinstance(o, (list, tuple, set, frozenset, deque)):
            stack.extend(o)
        elif hasattr(o, "__dict__") and not isinstance(o, type):
            stack.extend(vars(o).values())
    return n


def _resident() -> Tuple[Optional[int], int]:
    """The process's resident memory now (``None`` off Linux) and at its peak, bytes: Linux's
    VmRSS and VmHWM, one counter's two readings."""
    try:
        kb = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
        return int(kb["VmRSS"].split()[0]) * 1024, int(kb["VmHWM"].split()[0]) * 1024
    except (OSError, ValueError, KeyError):
        # shortcut: ru_maxrss is in kB on Linux only (bytes on macOS); fix if the viewer runs on a Mac
        return None, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def main(argv=None) -> None:
    """One robot over ``--frames A-B`` (B inclusive, open end allowed), drawn as it runs: any folder
    of scans with ``--poses``, or a dataset's sequence (SemanticKITTI layout, a HeLiPR
    ``<Seq>/Deskewed_LiDAR/<Sensor>``) on its ground truth or ``--poses``
    (:func:`gelifish.io.read_pose_file`).  The poses start at the first scan's, as a robot's odometry
    does."""
    from gelifish.io import Sequence, read_pose_file

    ap = argparse.ArgumentParser(description="inlierpp live viewer: one robot")
    ap.add_argument("--seq", type=Path, required=True,
                    help="folder of .bin scans (float32 x y z i, in the numeric order of their names); or a "
                         "dataset's: SemanticKITTI layout (velodyne/, poses.txt) or HeLiPR <Seq>/Deskewed_LiDAR/<Sensor>")
    ap.add_argument("--poses", type=Path, default=None,
                    help="poses file, sensor -> world, taken as they are: .npy of (n, 4, 4) or text rows of 12 "
                         "(KITTI 3x4), one per scan; or text rows of 8 (TUM t x y z qx qy qz qw; t in s or ns), "
                         "nearest in time.  Default: the dataset's ground truth; needed where there is none.  "
                         "Given beside a ground truth, that is drawn too")
    ap.add_argument("--frames", default="0-", help="A-B, e.g. 0-1700 or 1500-")
    ap.add_argument("--config", type=Path, default=None, help="YAML (inlierpp, uplink sections; default: every default)")
    ap.add_argument("--sensor", default=None,
                    help="the config's sensors.<name> overrides to use (default: the scan folder's name, e.g. Ouster)")
    ap.add_argument("--sigma", type=float, default=None,
                    help="track covariance ellipsoids at this many standard deviations")
    a = ap.parse_args(argv)
    lo, _, hi = a.frames.partition("-")
    lo = int(lo or 0)
    seq = Sequence(a.seq)
    if a.poses is None and not seq.has_gt:
        ap.error(f"{a.seq}: no ground truth here; give the poses (--poses)")
    gt = None if a.poses is None else seq.poses   # the ground truth (None if none), drawn beside other poses
    T = seq.poses if a.poses is None else read_pose_file(a.poses, seq.stamps)
    pl = Pipeline(load(a.config, sensor=a.sensor or Path(seq.dir).name))
    up = Uplink(pl.cfg)                       # its payloads are only measured here, not sent
    seq.poses = np.linalg.inv(T[lo]) @ T
    v = Viewer(pl, sigma=a.sigma, title=f"inlierpp -- {Path(seq.dir).name} {a.frames}")
    for k, P, T_ws, stamp, _lab in seq.frames(lo, int(hi) + 1 if hi else None):
        if len(P) < 3:
            continue
        closures = pl.update(P, T_ws, stamp)
        if v.on_update(stamp, T_ws, closures, None if gt is None else gt[k], up.messages(pl, closures)) is False:
            return
    closures = pl.finish()
    v.finish(closures, up.messages(pl, closures))


if __name__ == "__main__":
    main()
