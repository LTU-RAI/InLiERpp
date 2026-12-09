<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/logo_dark.svg">
  <img src="figures/logo_light.svg" alt="InLiER++: one robot's front-end: keypoints, keyframes, loop closures">
</picture>

### GeLiFiSH keypoints, MSA keyframes and InLiER intra-loop closures, per-robot for multi-robot systems!

![Python](https://img.shields.io/badge/Python-00599C?logo=python&logoColor=ffdd54)
![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros&logoColor=white)
![Learning-free](https://img.shields.io/badge/Learning--free-55A868)
[![GeLiFiSH](https://img.shields.io/badge/GeLiFiSH-keypoints-DA8BC3)](https://github.com/LTU-RAI/GeLiFiSH)
[![opt-key](https://img.shields.io/badge/opt--key-keyframes-DD8452)](https://github.com/LTU-RAI/opt-key)
[![InLiER](https://img.shields.io/badge/InLiER-loop_closures-4C72B0)](https://github.com/LTU-RAI/InLiER)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](https://choosealicense.com/licenses/mit/)
![Linux](https://img.shields.io/badge/Linux-FCC624?logo=linux&logoColor=black)

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/pipeline_dark.svg">
    <img src="figures/pipeline_light.svg" alt="Scans from heterogeneous LiDARs go into GeLiFiSH, its keypoints into opt-key, its keyframes into InLiER, whose MINT also scores opt-key's redundancy. Out come intra-robot loop closures and a compact incremental uplink for inter-robot loop closures on the server" width="90%">
  </picture>
</p>

## 💡 Introduction

One robot's front-end. Registered scans go in. Keyframes, loop closures and uplink payloads for the server come out.

- [**GeLiFiSH**](https://github.com/LTU-RAI/GeLiFiSH) tracks persistent keypoints over a rolling map.
- [**opt-key**](https://github.com/LTU-RAI/opt-key) (MSA) decides which candidates become keyframes. Its redundancy term scores candidates with InLiER's MINT.
- [**InLiER**](https://github.com/LTU-RAI/InLiER) tokenizes each keyframe's tracks, then retrieves and verifies the robot's own loop closures.
- `inlierpp.Uplink` turns each new keyframe into one `bytes` payload ([PROTOCOL.md](PROTOCOL.md)).

The server ([CoMMerge++](https://github.com/sparolab/Commerge/tree/main/python/commergepp)) and the system that runs robots and server together ([Tok2Me](https://github.com/LTU-RAI/Tok2Me)) live in their own repos.

## 🚀 Quickstart

Python ≥ 3.10, a C++17 compiler, CMake and Eigen (`sudo apt install build-essential cmake libeigen3-dev python3-venv`): GeLiFiSH and InLiER compile their C++ cores during `pip install`. None of the three modules is on PyPI, so they install from `modules/`, before InLiER++.

```bash
git clone --recursive https://github.com/LTU-RAI/InLiERpp && cd InLiERpp
python3 -m venv .venv && . .venv/bin/activate           # every command below, and every run, in it
pip install scikit-build-core pybind11 cmake ninja      # GeLiFiSH builds without isolation
pip install --no-build-isolation modules/GeLiFiSH/python
pip install modules/InLiER modules/opt-key
pip install -e .                                         # ".[viz]": the live viewer too

python3 -c "import inlierpp; print(inlierpp.__version__)"
# 0.2.0
```

Why it needs a venv of its own, and which module versions it pins, is in [Installation](docs/installation.md).

### As a library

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

## 🕹️ Run

On a recorded sequence, with the live viewer:

```bash
pip install -e ".[viz]"
python -m inlierpp.viz --seq <folder of .bin scans> --poses <poses file> --config config/inlierpp.yaml
```

`--seq` is any folder of `.bin` scans, with one pose per scan in `--poses`. The poses formats, the panels and feeding the viewer live are in [Viewer](docs/viewer.md).

On ROS 2 (Jazzy), the node in `ros/` runs the same loop on a registered point cloud. Build without the venv, run with it:

```bash
cd ~/ros2_ws && source /opt/ros/jazzy/setup.bash
colcon build --packages-select inlierpp_msgs inlierpp_ros && source install/setup.bash
source src/InLiERpp/.venv/bin/activate
ros2 launch inlierpp_ros inlierpp.launch.py config:=$PWD/src/InLiERpp/config/inlierpp.yaml robot:=a \
    cloud_topic:=/cloud_registered_body world_frame:=camera_init [rviz:=true] [use_sim_time:=true]
```

Its topics, settings and shutdown are in [ROS 2](ros/README.md).

## 📚 Documentation

| guide | what's in it |
|---|---|
| [Installation](docs/installation.md) | prerequisites, why a venv of its own, the pinned modules, the tests |
| [Viewer](docs/viewer.md) | running a recorded sequence, the poses formats, the panels, feeding it live |
| [ROS 2](ros/README.md) | the two packages, the node's input, settings and topics, shutdown, the replay check |
| [Uplink protocol](PROTOCOL.md) | the stream key and the keyframe messages, byte by byte |

## 🙏 Acknowledgements

Built on [**GeLiFiSH**](https://github.com/LTU-RAI/GeLiFiSH), [**opt-key**](https://github.com/LTU-RAI/opt-key) and [**InLiER**](https://github.com/LTU-RAI/InLiER). The live viewer uses [**Iridescence**](https://github.com/koide3/iridescence), through its [`pyridescence`](https://pypi.org/project/pyridescence/) bindings.

Thanks to [**Hogyun Kim**](https://github.com/hogyun2) for the fruitful discussions on localization and mapping, and on communication-efficient heterogeneous map merging, and to the whole [**SPARO Lab**](https://sparolab.github.io/) for hosting my research visit.

## 📝 Citation

InLiER++ has no paper of its own. If you use it, please consider citing the works it builds on:

```bibtex
@article{stathoulopoulos2026inlier,
  author={Stathoulopoulos, Nikolaos and Nikolakopoulos, George},
  journal={IEEE Robotics and Automation Letters},
  title={{InLiER: Learning-Free Heterogeneous LiDAR Place Recognition via Intermediate Mixed-Radix Structural Keypoint Tokenization}},
  year={2026},
  volume={11},
  number={10},
  pages={11275-11282},
  doi={10.1109/LRA.2026.3723737}
}
```
```bibtex
@article{stathoulopoulos2026gelifish,
  author={Stathoulopoulos, Nikolaos and Nikolakopoulos, George},
  title={{GeLiFiSH: Recursive LiDAR Keypoint Estimation with Ground and Moving Object Segmentation}},
  journal={arXiv preprint arXiv:2611.30402},
  year={2026}
}
```
```bibtex
@article{stathoulopoulos2025msa,
  author={Stathoulopoulos, Nikolaos and Kanellakis, Christoforos and Nikolakopoulos, George},
  journal={IEEE Robotics and Automation Letters},
  title={{A Minimal Subset Approach for Informed Keyframe Sampling in Large-Scale SLAM}},
  year={2026},
  volume={11},
  number={1},
  pages={738-745},
  doi={10.1109/LRA.2025.3636035}
}
```

## 📬 Contact

Questions or issues: [niksta@ltu.se](mailto:niksta@ltu.se) or open an issue
[here](https://github.com/LTU-RAI/InLiERpp/issues).
