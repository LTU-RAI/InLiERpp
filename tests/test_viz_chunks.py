"""The viewer's growing layers (`_Chunks`): what is on screen is every segment, once, and a draw uploads only the
pieces with new segments."""
from types import SimpleNamespace

import numpy as np

from inlierpp.viz import SEG_CHUNK, _Chunks


class FakeViewer:
    def __init__(self):
        self.on, self.uploads = {}, []
        self._viewer = SimpleNamespace(remove_drawable=lambda name: self.on.pop(name, None))

    def _segments(self, name, show, pairs, rgba, thickness):
        self.on[name] = np.asarray(pairs).reshape(-1, 2, 3)
        self.uploads.append(name)


def test_chunks():
    v, c, last = FakeViewer(), _Chunks("pp/traj"), None
    n = 2 * SEG_CHUNK + 5
    for i in range(n + 1):
        last = c.extend(last, np.array([i, 0.0, 0.0]))
        if i % 7 == 0 or i == n:
            v.uploads.clear()
            c.draw(v, True, (1, 0, 0, 1), 0.1)
            assert len(v.uploads) <= 2                     # the open piece, and one that just filled
    on = np.concatenate([v.on[f"pp/traj/{i}"] for i in range(3)])
    assert len(v.on) == 3 and np.array_equal(on, np.array(c.segs))
    assert np.array_equal(on[:, 1] - on[:, 0], np.tile([1.0, 0, 0], (n, 1)))   # one path, no gaps

    v.uploads.clear()
    c.draw(v, True, (1, 0, 0, 1), 0.1)
    assert not v.uploads                                   # nothing new: nothing uploaded
    c.draw(v, True, (1, 0, 0, 1), 0.2)                     # a knob: every piece again
    assert sorted(v.uploads) == [f"pp/traj/{i}" for i in range(3)]
    c.draw(v, False, (1, 0, 0, 1), 0.2)                    # hidden: none on screen
    assert not v.on
    c.draw(v, True, (1, 0, 0, 1), 0.2)
    assert np.array_equal(np.concatenate([v.on[f"pp/traj/{i}"] for i in range(3)]), np.array(c.segs))
