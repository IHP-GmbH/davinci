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
"""``sized`` of a hierarchical layer: the kept rows a shrink empties are never placed.

The decks find over-wide contacts as ``((cont - edgeseal) - x).sized(-d)
.sized(d)`` with ``2 d`` the contact's width: every drawn contact vanishes.
A planted via hierarchy (1/0) with an other layer (2/0):

  N     a 160 x 160 square, placed as a 6 x 5 array, R90, M45, and twice
        on one spot (a tie);
  B     a 160 x 400 bar, placed R0 and R90 (a quarter turn trades the
        sides);
  W     a 400 x 400 square, placed R0 and R270 (survives a shrink of 80);
  L     an L-shaped ring (a lone simple polygon, not a rectangle), M0;
  TOP   two N squares abutting (a crossing: the flat part), a 2/0 box
        cutting one array member (it goes flat) and one covering another
        (it drops out of ``via - other``).

Every answer is held to KLayout 0.30.9's flat one, polygon for polygon.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import pytest
from test_cpphier_partial import OTHER, VIA, _flat_built, _polygons, _polygons_kl

import davinci
from davinci import _cpphier
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpp_route(monkeypatch):
    """The C++ route on a CPU run, the router's floors off, everything on.

    Yields
    ------
    None
        Nothing; the session's route, device and switches afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    monkeypatch.setattr(_cpphier, "_SIZED", [True])
    was = (_cpphier.set_enabled(True), _cpphier.set_partial_enabled(True))
    yield
    _cpphier.set_partial_enabled(was[1])
    _cpphier.set_enabled(was[0])
    settings.device = before


def _contacts(path):
    """Write the hierarchy of the module docstring."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    via, other = layout.layer(*VIA), layout.layer(*OTHER)

    def cell(name, shape):
        made = layout.create_cell(name)
        made.shapes(via).insert(shape)
        return made

    n = cell("N", kdb.Box(0, 0, 160, 160))
    b = cell("B", kdb.Box(0, 0, 160, 400))
    w = cell("W", kdb.Box(0, 0, 400, 400))
    ell = cell("L", kdb.Polygon([kdb.Point(*p) for p in  # loop-ok: fixture
                                 ((0, 0), (500, 0), (500, 200), (200, 200), (200, 600), (0, 600))]))
    top = layout.create_cell("TOP")
    t = kdb.Trans
    top.insert(kdb.CellInstArray(n.cell_index(), t(0, 0), kdb.Vector(1000, 0), kdb.Vector(0, 1000), 6, 5))
    for trans in (t(t.R90, 10000, 0), t(t.M45, 12000, 0), t(14000, 0), t(14000, 0)):  # loop-ok: fixture
        top.insert(kdb.CellInstArray(n.cell_index(), trans))
    top.insert(kdb.CellInstArray(n.cell_index(), t(16000, 0)))
    top.insert(kdb.CellInstArray(n.cell_index(), t(16160, 0)))      # abuts: a crossing
    for trans in (t(20000, 0), t(t.R90, 22000, 0)):  # loop-ok: fixture
        top.insert(kdb.CellInstArray(b.cell_index(), trans))
    for trans in (t(30000, 0), t(t.R270, 32000, 1000)):  # loop-ok: fixture
        top.insert(kdb.CellInstArray(w.cell_index(), trans))
    top.insert(kdb.CellInstArray(ell.cell_index(), t(t.M0, 40000, 1000)))
    top.shapes(other).insert(kdb.Box(2100, 1100, 2300, 1300))    # cuts the member (2, 1)
    top.shapes(other).insert(kdb.Box(3900, 3900, 4200, 4200))    # covers the member (4, 4)
    layout.write(path)


def _subject(path):
    """Our ``via - other`` and KLayout's, flat and merged."""
    import klayout.db as kdb

    layout = davinci.Layout(path)
    ours = layout.read_layer(*VIA) - layout.read_layer(*OTHER)
    kl = kdb.Layout()
    kl.read(path)
    top = kl.top_cell()
    via = kdb.Region(top.begin_shapes_rec(kl.layer(*VIA)))
    other = kdb.Region(top.begin_shapes_rec(kl.layer(*OTHER)))
    return ours, via.merged() - other


# (our arguments in microns, KLayout's in dbu): shrinks every kept row
# survives, some survive, none survive; anisotropic; each corner mode
SHRINKS = [((-0.05,), (-50,)), ((-0.08,), (-80,)), ((-0.1,), (-100,)), ((-0.25,), (-250,)),
           ((-0.08, -0.05), (-80, -50, 2)), ((-0.05, -0.08), (-50, -80, 2)), ((-0.1, -0.21), (-100, -210, 2))]
MODES = (("diamond_limit", 0), ("octagon_limit", 1), ("acute_limit", 3), ("no_limit", 4))
SHRINKS += [((-0.08, mode), (-80, code)) for mode, code in MODES]  # loop-ok: fixture


@pytest.mark.parametrize("ours,kl", SHRINKS)
def test_a_shrink_answers_klayouts_polygons(tmp_path, ours, kl):
    path = str(tmp_path / "contacts.gds")
    _contacts(path)
    subject, want = _subject(path)
    assert isinstance(subject, _cpphier.HierCppLayer), _cpphier.route_counts()["refused"]
    got = subject.sized(*ours)
    # N and B (160 on their narrow side) vanish under a shrink of 80 or more
    # on both axes; then the layer's own flat region is never built
    vanish = max(kl[0], kl[1] if len(kl) == 3 else kl[0]) <= -80
    assert _flat_built(subject) != vanish
    assert _polygons(got) == _polygons_kl(want.sized(*kl))


@pytest.mark.parametrize("d", [0.08, 0.1, 0.05])
def test_the_contact_width_rule_answers_klayouts_polygons(tmp_path, d):
    # CntB.a: (cont - edgeseal - schottky).sized(-d).sized(d)
    path = str(tmp_path / "contacts.gds")
    _contacts(path)
    subject, want = _subject(path)
    got = subject.sized(-d).sized(d)
    dbu = round(d * 1000)
    assert _polygons(got) == _polygons_kl(want.sized(-dbu).sized(dbu))
    if d >= 0.08:
        assert not _flat_built(subject)


def test_every_kept_row_vanishing_leaves_the_flat_part_alone(tmp_path):
    path = str(tmp_path / "contacts.gds")
    _contacts(path)
    subject, want = _subject(path)
    # the kept rows no wider than 160 on their narrow side: N and B, which
    # a shrink of 80 empties; the flat part (the crossing, the cut member)
    # is sized on the route, and so is the growth after it
    narrow = subject.with_bbox_min(0.0, 0.161)
    assert isinstance(narrow, _cpphier.HierCppLayer) and narrow._hier_rows().size
    before = _cpphier.route_counts()["hier"].get("sized", 0)
    shrunk = narrow.sized(-0.08)
    assert isinstance(shrunk, _cpphier.HierCppLayer)
    assert shrunk._hier_rows().size == 0
    assert _cpphier.route_counts()["hier"]["sized"] == before + 1
    grown = shrunk.sized(0.08)
    assert isinstance(grown, _cpphier.HierCppLayer)
    assert not _flat_built(narrow)
    kl = want.with_bbox_min(0, 161, False).sized(-80).sized(80)
    assert kl.is_empty(), "every narrow polygon vanishes, the flat part's too"
    assert _polygons(grown) == _polygons_kl(kl)


@pytest.mark.parametrize("args", [(0.03,), (-0.08,), (-0.05,)])
def test_the_switch_gives_the_routes_answer(tmp_path, monkeypatch, args):
    path = str(tmp_path / "contacts.gds")
    _contacts(path)
    on = _subject(path)[0].sized(*args)
    monkeypatch.setattr(_cpphier, "_SIZED", [False])
    off = _subject(path)[0].sized(*args)
    assert not isinstance(off, _cpphier.HierCppLayer)
    assert _polygons(on) == _polygons(off)
