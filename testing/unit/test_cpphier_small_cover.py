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
"""A small ISOLATED read against a large read not merged yet (``placed_partner_bits``) against KLayout.

A planted pin block. Cell STD draws metal (8/0) and pins (8/2), as a
standard cell does: two rails abutting the neighbours', a column of metal
dots, and four pins --

  P1  exactly a metal box (every pin edge on a metal edge)
  P2  over two metal boxes that overlap inside it (an edge of the metal's
      rows runs through the pin, though their union covers it)
  P3  over a metal ring drawn as four boxes, part of it over the ring's hole
  P4  beside a metal box, sharing one edge with it (no area in common)

The top cell places STD in a 6 x 4 array, once mirrored and once turned,
and draws metal of its own over P3's hole in ONE image (that image's answer
differs from the others'), and two pins: one half over a top metal box,
one sharing an edge with a top metal box from outside.

The pins never touch one another (an isolated read); the metal places more
than four times the pins' images. Every answer is held to KLayout 0.30.9's
flat answer as a point set (an exclusive or that is empty), and the route
taken is held to be the view's (a :class:`HierCppLayer`, whose rows the
checks that follow read hierarchically) with the partner never merged whole.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import pytest

import davinci
from davinci import _cppcmds, _cpphier, _cpphier_cover, cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

METAL, PIN, EMPTY = (8, 0), (8, 2), (10, 0)


@pytest.fixture(autouse=True)
def _cpp_route(monkeypatch):
    """The C++ route on a CPU run, the router's size floor off.

    Yields
    ------
    None
        Nothing; the session's route, device and switches afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    # the placed-partner route at the block's scale, as at a chip's: its
    # partners are a few hundred images here, millions there
    monkeypatch.setattr(_cpphier_cover, "PLACED_PARTNER_MIN_IMAGES", 0)
    # the near path at the block's scale, as at a chip's (greyhound_09: 3.1 M
    # pin images, 13.6 M metal1 images): it declines the pins (106 images x
    # 5 > the metal's 444) and takes the rows that go flat (about 28)
    monkeypatch.setattr(_cppcmds, "_SPLIT_MIN_ROWS", 0)
    monkeypatch.setattr(_cppcmds, "_NEAR_SHARE", 5)
    was = _cpphier.set_enabled(True)
    was_cover = _cpphier_cover.set_cover_enabled(True, small_receiver=True)
    yield
    _cpphier_cover.set_cover_enabled(was_cover, small_receiver=True)
    _cpphier.set_enabled(was)
    settings.device = before


def _boxes(layout, cell, layer, boxes):
    """Insert boxes on one layer of a cell."""
    import klayout.db as kdb

    for x0, y0, x1, y1 in boxes:  # loop-ok: fixture
        cell.shapes(layout.layer(*layer)).insert(kdb.Box(x0, y0, x1, y1))


#: STD's metal: rails, dots, P1's box, P2's two overlapping boxes, P3's ring
#: as four boxes (its hole 1400..1600 x 700..1100), P4's neighbour.
STD_METAL = [(0, 0, 2000, 200), (0, 1800, 2000, 2000)] \
    + [(100 + 200 * k, 250, 150 + 200 * k, 300) for k in range(8)] \
    + [(200, 400, 600, 1400),
       (800, 400, 1000, 1000), (800, 900, 1000, 1400),
       (1200, 400, 1400, 1400), (1600, 400, 1800, 1400), (1400, 400, 1600, 700), (1400, 1100, 1600, 1400)]
#: P1, P2, P3, P4.
STD_PINS = [(200, 400, 600, 1400), (850, 500, 950, 1300), (1300, 600, 1700, 1200), (1000, 400, 1100, 1400)]


def _block(path, foreign=True):
    """Write the planted pin block of the module docstring.

    Parameters
    ----------
    path : str
        The GDS file to write.
    foreign : bool, optional
        Draw the top cell's metal over P3's hole in one image.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    std = layout.create_cell("STD")
    _boxes(layout, std, METAL, STD_METAL)
    _boxes(layout, std, PIN, STD_PINS)
    top = layout.create_cell("TOP")
    top.insert(kdb.CellInstArray(std.cell_index(), kdb.Trans(0, 0),
                                 kdb.Vector(2000, 0), kdb.Vector(0, 2000), 6, 4))
    top.insert(kdb.CellInstArray(std.cell_index(), kdb.Trans(kdb.Trans.M0, 0, -1000)))
    top.insert(kdb.CellInstArray(std.cell_index(), kdb.Trans(kdb.Trans.R90, 20000, 0)))
    if foreign:
        # over P3's hole in the array's member (1, 1) only
        _boxes(layout, top, METAL, [(3350, 2650, 3650, 3150)])
    # a pin half over a top metal box; a pin sharing an edge with one
    _boxes(layout, top, METAL, [(30000, 0, 31000, 1000), (30000, 3000, 31000, 4000)])
    _boxes(layout, top, PIN, [(30500, 200, 31500, 800), (31000, 3200, 31400, 3800)])
    layout.write(path)


def _region_of_rings(x, y, sizes):
    """A KLayout region of a ring stream (holes keyholed), merged."""
    import klayout.db as kdb

    region, start = kdb.Region(), 0
    for n in sizes.tolist():  # loop-ok: fixture
        region.insert(kdb.Polygon([kdb.Point(int(px), int(py))
                                   for px, py in zip(x[start:start + n].tolist(), y[start:start + n].tolist())],
                                  True))
        start += n
    return region.merged()


def _klayout(path, run):
    """KLayout 0.30.9's flat answer, merged."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    regions = {key: kdb.Region(top.begin_shapes_rec(layout.layer(*key)))
               for key in (METAL, PIN, EMPTY)}  # loop-ok: three layers
    return run(regions).merged()


def _same_as_klayout(layer, path, run):
    """Whether our answer is KLayout's point set, polygon for polygon."""
    ours = _region_of_rings(*cpproute.CppLayer.adopt(layer)._cpp_region().rings())
    theirs = _klayout(path, run)
    return (ours ^ theirs).is_empty() and ours.count() == theirs.count()


def _open(path):
    """The block's reads, keyed by layer."""
    layout = davinci.Layout(path)
    return layout, {key: layout.read_layer(*key) for key in (METAL, PIN, EMPTY)}  # loop-ok: three


def _taken():
    """How many booleans the small receiver's cover answered so far."""
    return _cpphier.route_counts()["hier"].get("small read related to placed images", 0)


def _metal_merged(reads):
    """Whether the metal read holds its merged region."""
    return object.__getattribute__(cpproute.CppLayer.adopt(reads[METAL]), "_handle") is not None


CASES = {
    "pin - metal": (lambda r: r[PIN] - r[METAL], lambda k: k[PIN] - k[METAL]),
    "pin & metal": (lambda r: r[PIN] & r[METAL], lambda k: k[PIN] & k[METAL]),
}


class TestASmallReadBesideALargeOne:
    """Each boolean is KLayout's, and the metal is never merged whole."""

    def test_the_pins_are_isolated_and_small(self, tmp_path):
        path = str(tmp_path / "pins.gds")
        _block(path)
        _layout, reads = _open(path)
        audit = _cpphier.audit_entry(reads[PIN])
        assert audit is not None and not audit.abutting

    @pytest.mark.parametrize("foreign", [True, False])
    @pytest.mark.parametrize("case", sorted(CASES))
    def test_the_boolean(self, tmp_path, case, foreign):
        path = str(tmp_path / "pins.gds")
        _block(path, foreign=foreign)
        _layout, reads = _open(path)
        before = _taken()
        ours, theirs = CASES[case]
        got = ours(reads)
        assert isinstance(got, _cpphier.HierCppLayer), type(got).__name__
        assert _taken() == before + 1
        assert not _metal_merged(reads)
        assert _same_as_klayout(got, path, theirs)

    def test_p2_and_p3_are_answered_in_their_cell(self, tmp_path):
        path = str(tmp_path / "pins.gds")
        _block(path, foreign=False)
        _layout, reads = _open(path)
        before = _cpphier.route_counts()["hier"].get("rows covered in their cells", 0)
        got = reads[PIN] - reads[METAL]
        # P2 reads cut (an inner edge of the metal's rows) and its cell's
        # metal covers it; P3 (over the hole) is not covered and goes flat
        assert _cpphier.route_counts()["hier"]["rows covered in their cells"] >= before + 1
        assert _same_as_klayout(got, path, lambda k: k[PIN] - k[METAL])

    def test_a_held_partner_keeps_the_view(self, tmp_path):
        path = str(tmp_path / "pins.gds")
        _block(path)
        _layout, reads = _open(path)
        cpproute.CppLayer.adopt(reads[METAL])._cpp_region()  # the read holds its merge
        assert _metal_merged(reads)
        before = _taken()
        got = reads[PIN] - reads[METAL]
        assert _taken() == before
        assert _same_as_klayout(got, path, lambda k: k[PIN] - k[METAL])

    def test_a_large_receiver_keeps_the_view(self, tmp_path, monkeypatch):
        path = str(tmp_path / "pins.gds")
        _block(path)
        _layout, reads = _open(path)
        monkeypatch.setattr(_cpphier_cover, "SMALL_RECEIVER_SHARE", 10 ** 9)
        before = _taken()
        got = reads[PIN] & reads[METAL]
        assert _taken() == before
        assert _same_as_klayout(got, path, lambda k: k[PIN] & k[METAL])

    @pytest.mark.parametrize("case", sorted(CASES))
    def test_the_switch(self, tmp_path, case):
        path = str(tmp_path / "pins.gds")
        _block(path)
        _layout, reads = _open(path)
        _cpphier_cover.set_cover_enabled(True, small_receiver=False)
        before = _taken()
        ours, theirs = CASES[case]
        got = ours(reads)
        assert _taken() == before
        assert _same_as_klayout(got, path, theirs)


class TestEmptyOperands:
    """An empty partner or receiver: KLayout's answer, without the cover."""

    def test_an_empty_partner(self, tmp_path):
        path = str(tmp_path / "pins.gds")
        _block(path)
        _layout, reads = _open(path)
        before = _taken()
        same = reads[PIN] - reads[EMPTY]
        none = reads[PIN] & reads[EMPTY]
        assert _taken() == before
        assert none.is_empty() and not same.is_empty()
        assert _same_as_klayout(same, path, lambda k: k[PIN] - k[EMPTY])

    @pytest.mark.parametrize("case", ["not", "and"])
    def test_an_empty_receiver(self, tmp_path, case):
        path = str(tmp_path / "pins.gds")
        _block(path)
        _layout, reads = _open(path)
        got = reads[EMPTY] - reads[METAL] if case == "not" else reads[EMPTY] & reads[METAL]
        assert got.is_empty()
        assert not _metal_merged(reads)
