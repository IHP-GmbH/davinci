# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""A merge audit's placement index: released past the budget, built again on its next query.

The index holds every placement record of the layout, and an audit lives as
long as its read; :data:`davinci._cppheld.INDEX_BUDGET` bounds how many stay
built. Held here: a released index answers every query exactly as before
(placed boxes, the image box, image relations), every view taken from the
audit stays valid (the row boxes are handed over, never copied), the
least recently used index goes first and the one used last always stays,
and the switch keeps them all.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import numpy as np
import pytest

import davinci
from davinci import _cppheld, _cpphier, cpproute
from davinci.settings import settings
from test_cpphier import SEAL, VIA, _planted

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpp_route(monkeypatch):
    """The C++ route on a CPU run, the router's size floor off, the release on.

    Yields
    ------
    None
        Nothing; the session's route, device and switches afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    was = (_cpphier.set_enabled(True), _cppheld.set_index_release_enabled(True))
    yield
    _cppheld.set_index_release_enabled(was[1])
    _cpphier.set_enabled(was[0])
    settings.device = before


def _answers(audit, seal):
    """Every query that walks the index, on one audit.

    Returns
    -------
    tuple
        The image box, the placed boxes touching it (sorted), and the
        relation of every row's images to the seal ring.
    """
    impl = audit.impl
    box = impl.image_box()
    placed = impl.placed_rows_touching(np.array([box], dtype=np.int64), cap=10**6)
    rings = cpproute.CppLayer.adopt(seal)._cpp_region().hull_and_hole_rings()
    related = impl.relate_images(*rings, wound=True)
    return box, sorted(map(tuple, placed.tolist())), related.tolist()


def test_a_released_index_answers_alike(tmp_path):
    path = str(tmp_path / "vias.gds")
    _planted(path, seal_frame="square")
    layout = davinci.Layout(path)
    via, seal = layout.read_layer(*VIA), layout.read_layer(*SEAL)
    audit = _cpphier._audit_of(via)
    assert audit is not None, _cpphier.route_counts()["refused"]
    impl = audit._impl
    boxes = audit.boxes.copy()
    address = audit.boxes.ctypes.data
    want = _answers(audit, seal)
    assert impl.index_held and impl.index_bytes() > 0
    assert impl.release_index()
    assert not impl.index_held and impl.index_bytes() == 0
    assert not impl.release_index()  # nothing left to free
    # the views taken before stay valid: the boxes were handed over
    assert audit.boxes.ctypes.data == address and np.array_equal(audit.boxes, boxes)
    assert np.asarray(impl.row_boxes()).ctypes.data == address
    assert _answers(audit, seal) == want
    assert impl.index_held
    # and once more: the boxes stay the audit's own after a rebuild
    assert impl.release_index()
    assert _answers(audit, seal) == want
    assert np.array_equal(audit.boxes, boxes)


def test_the_least_recently_used_index_goes_first(tmp_path, monkeypatch):
    path = str(tmp_path / "vias.gds")
    _planted(path)
    monkeypatch.setattr(_cppheld, "INDEX_BUDGET", 0)
    first = _cpphier._audit_of(davinci.Layout(path).read_layer(*VIA))
    assert first._impl.index_held
    second = _cpphier._audit_of(davinci.Layout(path).read_layer(*VIA))
    # nothing beyond the newest fits a budget of 0
    assert second._impl.index_held and not first._impl.index_held
    box = first.impl.image_box()  # the older one's query rebuilds it
    assert first._impl.index_held and not second._impl.index_held
    assert box == second.impl.image_box()


def test_a_budget_keeps_what_fits(tmp_path, monkeypatch):
    path = str(tmp_path / "vias.gds")
    _planted(path)
    first = _cpphier._audit_of(davinci.Layout(path).read_layer(*VIA))
    monkeypatch.setattr(_cppheld, "INDEX_BUDGET", first._impl.index_bytes())
    second = _cpphier._audit_of(davinci.Layout(path).read_layer(*VIA))
    assert first._impl.index_held and second._impl.index_held
    third = _cpphier._audit_of(davinci.Layout(path).read_layer(*VIA))
    assert third._impl.index_held and second._impl.index_held and not first._impl.index_held


def test_the_switch_keeps_every_index(tmp_path, monkeypatch):
    path = str(tmp_path / "vias.gds")
    _planted(path)
    monkeypatch.setattr(_cppheld, "INDEX_BUDGET", 0)
    _cppheld.set_index_release_enabled(False)
    first = _cpphier._audit_of(davinci.Layout(path).read_layer(*VIA))
    second = _cpphier._audit_of(davinci.Layout(path).read_layer(*VIA))
    assert first._impl.index_held and second._impl.index_held


def test_a_query_answers_alike_after_the_release(tmp_path, monkeypatch):
    # through a command: a partial boolean relates the read's images
    path = str(tmp_path / "vias.gds")
    _planted(path, seal_frame="square")
    want = None
    for budget in (1 << 40, 0):  # loop-ok: two runs
        monkeypatch.setattr(_cppheld, "INDEX_BUDGET", budget)
        layout = davinci.Layout(path)
        via, seal = layout.read_layer(*VIA), layout.read_layer(*SEAL)
        _cpphier._audit_of(via)._impl.release_index()
        x, y, sizes = cpproute.CppLayer.adopt(via - seal)._cpp_region().rings()
        got = (x.tolist(), y.tolist(), sizes.tolist())
        assert want is None or got == want
        want = got
