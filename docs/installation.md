# Installation

## Prerequisites

- Python ≥ 3.10.
- A C++17 compiler, CMake and Eigen: GeLiFiSH and InLiER compile their C++ cores during `pip install`.

```bash
sudo apt install build-essential cmake libeigen3-dev python3-venv
```

## Install

```bash
git clone --recursive https://github.com/LTU-RAI/InLiERpp && cd InLiERpp
python3 -m venv .venv && . .venv/bin/activate           # every command below, and every run, in it
pip install scikit-build-core pybind11 cmake ninja      # GeLiFiSH builds without isolation
pip install --no-build-isolation modules/GeLiFiSH/python
pip install modules/InLiER modules/opt-key
pip install -e .                                         # ".[viz]": the live viewer too
```

None of the three modules is on PyPI: install them from `modules/` before InLiERpp.

## A venv of its own

Use a venv of its own, not the system Python (which Ubuntu marks externally managed) or a user install (`~/.local` is loaded by every system-Python process, ROS's included).

The server (CoMMergepp) has its own copy of InLiER under the same package name, so it needs a separate env too: the last install into a shared env would replace the other's InLiER without a warning.

## Pinned modules

The submodules are pinned: GeLiFiSH `v1.0.2`, InLiER `v1.2.1`, opt-key `v1.0.1`.

## Tests

```bash
pip install -e ".[test]" && pytest tests
```
