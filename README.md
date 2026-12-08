# InLiER++

One robot's front-end. Registered scans go in. Keyframes, loop closures and uplink payloads for the server come out.

- [GeLiFiSH](https://github.com/LTU-RAI/GeLiFiSH) tracks persistent keypoints over a rolling map.
- [opt-key](https://github.com/LTU-RAI/opt-key) (MSA) decides which candidates become keyframes. Its redundancy term scores candidates with InLiER's MINT.
- [InLiER](https://github.com/LTU-RAI/InLiER) tokenises each keyframe's tracks, then retrieves and verifies the robot's own loop closures.
- `inlierpp.Uplink` turns each new keyframe into one `bytes` payload ([PROTOCOL.md](PROTOCOL.md)).

The server (CoMMerge++) and the system that runs robots and server together (Tok2Me) live in their own repos.

## Install

```bash
git clone --recursive https://github.com/LTU-RAI/InLiERpp && cd InLiERpp
python3 -m venv .venv && . .venv/bin/activate           # every command below, and every run, in it
pip install scikit-build-core pybind11 cmake ninja      # GeLiFiSH builds without isolation
pip install --no-build-isolation modules/GeLiFiSH/python
pip install modules/InLiER modules/opt-key
pip install -e .                                         # ".[viz]": the live viewer too
```

GeLiFiSH and InLiER compile their C++ cores during `pip install` (`sudo apt install build-essential cmake libeigen3-dev python3-venv`).
None of the three modules is on PyPI: install them from `modules/` before InLiERpp.

Use a venv of its own, not the system Python (which Ubuntu marks externally managed) or a user install (`~/.local` is loaded by every system-Python process, ROS's included).
The server (CoMMergepp) has its own copy of InLiER under the same package name, so it needs a separate env too: the last install into a shared env would replace the other's InLiER without a warning.

The submodules are pinned: GeLiFiSH `v1.0.1`, InLiER `v1.2.0`, opt-key `v1.0.0`.

## Use

```python
import inlierpp

cfg = inlierpp.load("config/inlierpp.yaml", sensor="Ouster")   # None: every default
pl, up = inlierpp.Pipeline(cfg), inlierpp.Uplink(cfg)
send_key(up.key)                                    # u4: the server checks it against its own
for points, T_ws, stamp in scans:                  # sensor-frame points, sensor -> world pose
    closures = pl.update(points, T_ws, stamp)
    for payload in up.messages(pl, closures):      # one per new keyframe
        send(payload)
closures = pl.finish()
for payload in up.messages(pl, closures):
    send(payload)
```

`config/inlierpp.yaml` lists every key with its default.

## Viewer

One robot over a recorded sequence, drawn as it runs: GeLiFiSH's map, scan and tracks, with the keyframes, closures, MSA's window and the descriptor images on top.

```bash
pip install -e ".[viz]"
python -m inlierpp.viz --seq ~/data/helipr/Town3/Deskewed_LiDAR/Ouster --poses ~/data/helipr/Town3/fast_lio/Ouster_poses.npy --frames 0- --config config/inlierpp.yaml
python -m inlierpp.viz --seq <folder of .bin scans> --poses <poses file> --config config/inlierpp.yaml
```

`--seq` is any folder of `.bin` scans (float32 x y z i) with its poses in `--poses`: a `.npy` of one 4×4 pose per scan, text rows of 12 (KITTI 3x4), one per scan, or text rows of 8 (TUM `t x y z qx qy qz qw`), nearest in time. A dataset's sequence (SemanticKITTI layout, HeLiPR session) runs on its ground truth unless `--poses` gives others; then its ground truth is drawn beside them. `--sensor` picks the config's per-sensor overrides (default: the scan folder's name).
The window opens paused on the first scan; press play.
Every setting is in the menu bar's menus; the panels sit in a fixed layout, in phi-SLAM's theme: "InLiER" (descriptor images, closures, each query's score against the threshold), "Uplink" (message sizes, field by field) and "GeLiFiSH" on the left, "MSA window" (the last window as a strip, the keyframes' totals and the last 1 km of their gaps against the bounds) and "Runtime and memory" (time per component against the scan period, per-scan history, memory held and resident over the run) along the bottom; "Layout" sizes them and the font, and a figure without room says so.
A live driver (e.g. Tok2Me's robot with live odometry) feeds `inlierpp.viz.Viewer.on_update` one scan at a time instead, with the payloads it sends (`payloads=up.messages(pl, closures)`) for the "Uplink" panel.

## Tests

```bash
pip install -e ".[test]" && pytest tests
```
