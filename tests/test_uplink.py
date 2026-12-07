"""The uplink encoder against the v1 fixture (fixtures/make_uplink_v1.py, PROTOCOL.md)."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import inlierpp
from inlierpp.uplink import VERSION, decode, parse

ROOT = Path(__file__).resolve().parents[1]
FIX = np.load(ROOT / "fixtures" / "uplink_v1.npz")
HELLO = json.loads((ROOT / "fixtures" / "uplink_v1_hello.json").read_text())


def row(name, i):
    off = FIX[name + "_off"]
    return FIX[name][off[i]:off[i + 1]]


def payloads():
    return [row("inc", i).tobytes() for i in range(len(FIX["in_k"]))]


@pytest.fixture(scope="module")
def cfg():
    return inlierpp.load(ROOT / "config" / "inlierpp.yaml", HELLO["sensor"])


def test_encoder_reproduces_fixture(cfg):
    up = inlierpp.Uplink(cfg)
    pl = SimpleNamespace(cfg=cfg, keyframes={}, T_ws={}, planes={}, ids={}, queries=[])
    for i, (k, payload) in enumerate(zip(FIX["in_k"].tolist(), payloads())):
        kp = SimpleNamespace(p=row("in_p", i), T_ground=FIX["in_T_ground"][i])
        pl.keyframes = {k: (kp, SimpleNamespace(token_id=row("in_tok", i).astype(np.uint32)))}
        pl.T_ws, pl.planes, pl.ids = {k: FIX["in_T_ws"][i]}, {k: FIX["in_plane"][i]}, {k: row("in_ids", i)}
        pl.queries = [SimpleNamespace(k=k)]
        closures = [SimpleNamespace(query=k, match=int(j), T=T.reshape(4, 4))
                    for j, T in zip(row("in_loop_match", i), row("in_loop_T", i))]
        assert up.messages(pl, closures) == [payload], f"keyframe {k}"


def test_parse_matches_decoded():
    bits = HELLO["residual_bits"]
    for i, payload in enumerate(payloads()):
        m = parse(payload, bits, True)
        assert m.to_bytes() == payload
        assert m.k == FIX["in_k"][i] and m.base == FIX["dec_base"][i]
        assert np.array_equal(decode(m.tokens), row("dec_tok", i))
        assert len(m.res) == (3 * len(row("dec_tok", i)) * bits + 7) // 8
        v = np.frombuffer(m.pose, "<f4").astype(np.float64)
        assert np.allclose(Rotation.from_rotvec(v[:3]).as_matrix(), FIX["dec_pose"][i][:3, :3], atol=1e-12)
        assert [j for j, _ in m.loops] == row("dec_loop_match", i).tolist()


def test_parse_rejects_truncation():
    payload = max(payloads(), key=len)
    with pytest.raises((ValueError, IndexError)):
        parse(payload[:60], HELLO["residual_bits"], True)


def test_hello(cfg):
    h = inlierpp.Uplink(cfg).hello()
    json.dumps(h)
    assert h["protocol"] == VERSION == HELLO["protocol"]
    for key in ("residual_bits", "incremental", "layout"):
        assert h[key] == HELLO[key], key
    assert set(h["versions"]) == {"inlierpp", "gelifish", "inlier", "optkey"}
    assert set(h["config"]) == {"inlierpp", "uplink"}
