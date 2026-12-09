"""inlierpp.closures.gate: candidates() shortlists only keyframes inside the gate, the best topk by MINT."""
from types import SimpleNamespace

import pytest

import inlierpp
from inlierpp.pipeline import candidates


class Matcher:
    """MINT ranks the first n ids (of ``ids``, if given) by a fixed score; its default size is 3; BEAM
    keeps the order it is given.  Records which ids MINT scored."""

    def __init__(self, scores):
        self.scores, self.scored = scores, None

    def shortlist(self, tokens, topk=None, max_db_index=None, ids=None, verbose=False):
        self.scored = [i for i in range(max_db_index) if ids is None or i in ids]
        ranked = sorted(self.scored, key=lambda i: -self.scores[i])
        return SimpleNamespace(ids=ranked[:3 if topk is None else topk])

    def beam_score(self, tokens, ids, verbose=False):
        return SimpleNamespace(ids=list(ids), best_shifts=[0] * len(ids))


def test_candidates_gate():
    m, tokens = Matcher([9, 8, 7, 6, 5, 4]), [1]
    ungated = candidates(m, tokens, 6, 10)
    assert [i for i, _ in ungated] == [0, 1, 2]
    assert candidates(m, tokens, 6, 10, near=set(range(6)), topk=3) == ungated   # a gate holding all, same size
    assert [i for i, _ in candidates(m, tokens, 6, 10, near={1, 4, 5}, topk=2)] == [1, 4]   # MINT order, topk
    assert m.scored == [1, 4, 5]                                                 # MINT scored the gate only
    assert [i for i, _ in candidates(m, tokens, 6, 10, near={1, 4, 5})] == [1, 4, 5]
    assert [i for i, _ in candidates(m, tokens, 5, 10, near={1, 4, 5})] == [1, 4]           # only the first n
    assert candidates(m, tokens, 6, 10, near=set()) == []                    # nothing near: no query


def test_gate_config(tmp_path):
    assert inlierpp.load().inlierpp.closures.gate is False
    p = tmp_path / "c.yaml"
    p.write_text("inlierpp: {closures: {gate: true}}\n")
    assert inlierpp.load(p).inlierpp.closures.gate is True
    p.write_text("inlierpp: {closures: {gate: 'false'}}\n")
    with pytest.raises(ValueError, match="gate is true or false"):
        inlierpp.load(p)
