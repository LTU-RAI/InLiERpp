# InLiER++

One robot's front-end. Registered scans go in. Keyframes, loop closures and uplink payloads for the server come out.

- [GeLiFiSH](https://github.com/LTU-RAI/GeLiFiSH) tracks persistent keypoints over a rolling map.
- [opt-key](https://github.com/LTU-RAI/opt-key) (MSA) decides which candidates become keyframes. Its redundancy term scores candidates with InLiER's MINT.
- [InLiER](https://github.com/LTU-RAI/InLiER) tokenises each keyframe's tracks, then retrieves and verifies the robot's own loop closures.
- `inlierpp.Uplink` turns each new keyframe into one `bytes` payload ([PROTOCOL.md](PROTOCOL.md)).

The server (CoMMerge++) and the system that runs robots and server together (Tok2Me) live in their own repos.

## Install

```bash
git clone --recursive https://github.com/nstathou/InLiERpp && cd InLiERpp
pip install modules/GeLiFiSH/python modules/InLiER modules/opt-key
pip install -e .
```

The submodules are pinned: GeLiFiSH `iv27` (v1.0.0), InLiER `v1.2.0`, opt-key `v1.0.0`.

## Use

```python
import inlierpp

cfg = inlierpp.load("config/inlierpp.yaml", sensor="Ouster")   # None: every default
pl, up = inlierpp.Pipeline(cfg), inlierpp.Uplink(cfg)
send_hello({**up.hello(), "robot": "a"})           # JSON-ready dict; once, first, and on reconnect
for points, T_ws, stamp in scans:                  # sensor-frame points, sensor -> world pose
    closures = pl.update(points, T_ws, stamp)
    for payload in up.messages(pl, closures):      # one per new keyframe
        send(payload)
closures = pl.finish()
for payload in up.messages(pl, closures):
    send(payload)
```

`config/inlierpp.yaml` lists every key with its default.

## Tests

```bash
pip install -e ".[test]" && pytest tests
```
