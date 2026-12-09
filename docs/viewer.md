# Viewer

One robot over a recorded sequence, drawn as it runs: GeLiFiSH's map, scan and tracks, with the keyframes, closures, MSA's window and the descriptor images on top.

```bash
pip install -e ".[viz]"
python -m inlierpp.viz --seq ~/data/helipr/Town3/Deskewed_LiDAR/Ouster --poses ~/data/helipr/Town3/fast_lio/Ouster_poses.npy --frames 0- --config config/inlierpp.yaml
python -m inlierpp.viz --seq <folder of .bin scans> --poses <poses file> --config config/inlierpp.yaml
```

## Input

`--seq` is any folder of `.bin` scans (float32 x y z i) with its poses in `--poses`: a `.npy` of one 4×4 pose per scan, text rows of 12 (KITTI 3x4), one per scan, or text rows of 8 (TUM `t x y z qx qy qz qw`), nearest in time.

A dataset's sequence (SemanticKITTI layout, HeLiPR session) runs on its ground truth unless `--poses` gives others; then its ground truth is drawn beside them.

`--sensor` picks the config's per-sensor overrides (default: the scan folder's name).

## The window

The window opens paused on the first scan; press play.

Every setting is in the menu bar's menus. The panels sit in a fixed layout, in phi-SLAM's theme:

- On the left: "InLiER" (descriptor images, closures, each query's score against the threshold), "Uplink" (message sizes, field by field) and "GeLiFiSH".
- Along the bottom: "MSA window" (the last window as a strip, the keyframes' totals and the last 1 km of their gaps against the bounds) and "Runtime and memory" (time per component against the scan period, per-scan history, memory held and resident over the run).
- "Layout" sizes them and the font, and a figure without room says so.

## Feeding it live

A live driver (e.g. Tok2Me's robot with live odometry) feeds `inlierpp.viz.Viewer.on_update` one scan at a time instead, with the payloads it sends (`payloads=up.messages(pl, closures)`) for the "Uplink" panel.

The ROS 2 node opens the same viewer on its own pipeline; see [ROS 2](../ros/README.md).
