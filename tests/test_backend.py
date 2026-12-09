"""The back-end process: a failure in it comes back as an error, not a hang; closing it twice is fine."""
import pytest

from inlierpp import Pipeline


def test_backend_failure_and_close():
    pl = Pipeline()
    pl._outbox.put(("not", "a", "candidate"))           # what no candidate looks like: the back end fails
    pl._sent += 1
    with pytest.raises(RuntimeError, match="back end failed"):
        pl._collect(wait=True)
    pl.close()
    pl.close()
    assert pl._worker.returncode is not None


def test_backend_finish_empty():
    pl = Pipeline()
    assert pl.finish() == [] and pl._worker.returncode == 0
