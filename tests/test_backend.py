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


def test_query_scan_is_the_scan_handed_over_at():
    """A result taken scans later still names the scan its candidate went to the back end at."""
    from types import SimpleNamespace

    from inlierpp.pipeline import Query
    pl = Pipeline()
    pl._at[5] = 17                                       # candidate 5, handed over at scan 17
    q = Query(3)                                         # MSA picked keyframe 3 on candidate 5
    pl._take(SimpleNamespace(k=5, picked=[], first=5, queries=[q], closures=[], timers=[], window=None,
                             window_indices=[], events=0, draws=0))
    assert pl.queries == [q] and q.scan == 17 and 5 not in pl._at
    pl.close()
