"""inlierpp.robot: a ROS name or empty, and kept out of the stream key."""
import pytest

import inlierpp


def cfg(tmp_path, robot):
    p = tmp_path / "c.yaml"
    p.write_text(f"inlierpp: {{robot: {robot!r}}}\n")
    return inlierpp.load(p)


def test_robot(tmp_path):
    assert inlierpp.load().inlierpp.robot == ""
    assert cfg(tmp_path, "fleet/robot_a").inlierpp.robot == "fleet/robot_a"
    assert inlierpp.Uplink(cfg(tmp_path, "a")).key == inlierpp.Uplink(inlierpp.load()).key
    for bad in ("1a", "a-b", "/a", "a/", "a b"):
        with pytest.raises(ValueError, match="not a ROS name"):
            cfg(tmp_path, bad)
