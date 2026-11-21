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
"""``raw`` -- the merged-semantics escape.

The reference's ``raw`` sets ``merged_semantics = false`` on a region:
its polygons are then "considered as is", each one alone in every
per-polygon predicate, each sized on its own, each counted. This engine
reads rows as they are already; what it lacked was the ROWS, because a
command that generates polygons merges its answer on the way out and
the raw ones were gone. ``raw()`` hands them back.

THE CHAIN THIS EXISTS FOR is gf180's ``NAT.6``, fenced on exactly this:

    nets(...).space(20, ...).polygons(0.001).raw().inside(nat)

Two space markers meeting at a corner overlap once enlarged; merged
they are one L straddling ``nat``'s edge and inside nothing, raw the
marker ``nat`` contains whole is found. The fence measured 2 markers
and 1 inside under raw against 1 and 0 merged, on an L-shaped slot in
a plate; that construction is replayed here.

EVERY NUMBER IS KLAYOUT 0.30.9'S, computed in process on the same
shapes with ``merged_semantics`` set the way the command under test
sets it, and the geometry is compared through the reference's own XOR.
Three facts about the reference were MEASURED before this was written
and shape the contract: a raw region's ``count`` and ``area`` are the
raw rows' (2 and 200 for two overlapping 10 um squares, against 175
merged); a layer derived from a raw one -- ``inside``, ``sized``, a
boolean -- comes back CLEAN, holding the rows the raw operation made;
and ``+`` keeps its LEFT operand's state.
"""

import klayout.db as kdb
import pytest

import davinci


U = 1000


def _rect(x0, y0, x1, y1):
    """A rectangle's four corners, in dbu."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


# The overlapping pair: two 10 um squares sharing a 5 um square.
PAIR = [_rect(0, 0, 10 * U, 10 * U), _rect(5 * U, 5 * U, 15 * U, 15 * U)]
BIG = _rect(-1 * U, -1 * U, 20 * U, 20 * U)
SMALL = _rect(0, 0, 12 * U, 12 * U)
FAR = _rect(12 * U, 12 * U, 20 * U, 20 * U)
# Three squares in a row whose merge is one rectangle.
ROW = [_rect(0, 0, 10 * U, 10 * U), _rect(5 * U, 0, 15 * U, 10 * U),
       _rect(10 * U, 0, 20 * U, 10 * U)]
# The NAT.6 probe: a 20 um plate with an L-shaped 0.4 um slot, and a
# nat box that contains the slot's horizontal arm and crosses the
# vertical one.
PLATE = _rect(0, 0, 20 * U, 20 * U)
SLOT = [_rect(2 * U, 8 * U, 12 * U, 8400), _rect(11600, 8 * U, 12 * U, 18 * U)]
NAT = _rect(0, 0, 20 * U, 12 * U)


def _region(rings, raw=False):
    """A KLayout region over rings, raw or clean."""
    region = kdb.Region()
    for ring in rings:
        region.insert(kdb.Polygon([kdb.Point(*p) for p in ring]))
    region.merged_semantics = not raw
    return region


def _region_of(layer):
    """A davinci polygon layer as a KLayout region of its rows, raw."""
    x, y, sizes, _ = layer.row_vertices()
    region = kdb.Region()
    off = 0
    for n in [int(v) for v in sizes]:               # loop-ok: rows
        pts = [kdb.Point(int(x[off + i]), int(y[off + i]))
               for i in range(n)]
        off += n
        region.insert(kdb.Polygon(pts, True))
    region.merged_semantics = False
    return region


def _same_ground(got, want):
    """The two cover the same ground, whatever their rows."""
    assert (_region_of(got).merged() ^ want.merged()).area() == 0


@pytest.fixture
def layers(tmp_path):
    """Every shape above on its own layer of one layout.

    Returns
    -------
    dict
        Name to davinci layer: ``pair``, ``big``, ``small``, ``far``,
        ``row``, ``metal`` (the plate minus its slot) and ``nat``.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    numbered = {"pair": (1, PAIR), "big": (2, [BIG]), "small": (3, [SMALL]),
                "far": (4, [FAR]), "row": (5, ROW), "nat": (6, [NAT])}
    for _name, (num, rings) in numbered.items():
        lay = layout.layer(num, 0)
        for ring in rings:
            top.shapes(lay).insert(kdb.Polygon([kdb.Point(*p) for p in ring]))
    metal = kdb.Region(kdb.Polygon([kdb.Point(*p) for p in PLATE]))
    for ring in SLOT:
        metal -= kdb.Region(kdb.Polygon([kdb.Point(*p) for p in ring]))
    for poly in metal.each():
        top.shapes(layout.layer(7, 0)).insert(poly)
    path = str(tmp_path / "raw.gds")
    layout.write(path)
    lay = davinci.Layout(path)
    out = {name: lay.read_layer(num, 0)
           for name, (num, _rings) in numbered.items()}
    out["metal"] = lay.read_layer(7, 0)
    return out


class TestTheNat6Chain:
    """The fenced rule's own pipeline, both ways, against the reference."""

    def test_the_markers_merged_and_raw(self, layers):
        """KLayout: 2 markers raw, 1 merged -- they overlap at the
        corner once enlarged by a database unit."""
        markers = layers["metal"].space(0.5).polygons(0.001)
        assert markers.size == 1
        assert not markers.is_raw()
        raw = markers.raw()
        assert raw.is_raw()
        assert raw.size == 2
        want = (_region([PLATE]) - _region(SLOT)).space_check(500).polygons(1)
        want.merged_semantics = False
        assert want.count() == 2
        _same_ground(raw, want)
        assert int(raw.area().value) == want.area()

    def test_raw_inside_finds_the_contained_marker(self, layers):
        """KLayout raw: 1 inside nat, the horizontal arm's marker;
        merged: 0, because the fused L straddles nat's edge."""
        markers = layers["metal"].space(0.5).polygons(0.001)
        assert markers.inside(layers["nat"]).size == 0
        got = markers.raw().inside(layers["nat"])
        assert got.size == 1
        assert not got.is_raw()
        want = (_region([PLATE]) - _region(SLOT)).space_check(500).polygons(1)
        want.merged_semantics = False
        want = want.inside(_region([NAT]))
        assert want.count() == 1
        assert int(got.area().value) == want.area()
        _same_ground(got, want)

    def test_the_rule_s_last_step(self, layers):
        """``comp.interacting(raw markers inside nat)`` -- a raw layer as
        an ARGUMENT is merged like any other, and the plate interacts."""
        markers = layers["metal"].space(0.5).polygons(0.001)
        found = markers.raw().inside(layers["nat"])
        assert layers["metal"].interacting(found).size == 1
        assert layers["metal"].interacting(markers.inside(layers["nat"])).size == 0


class TestWhatRawHandsBack:
    """The rows as produced, on the layers that merged them and the
    ones that did not."""

    def test_a_generated_layer_gives_its_premerge_rows(self, layers):
        """``extents`` is one box per MERGED polygon -- the reference's
        ``extents`` under merged semantics -- so the overlapping pair
        gives one box; on a raw receiver it is one box per row, unmerged,
        which is the reference's raw ``extents`` exactly. ``polygons``
        still merges its markers on the way out and keeps the rows it
        merged for ``raw()`` (the NAT.6 chain above)."""
        pair = layers["pair"]
        merged = pair.extents()
        assert merged.size == 1
        assert not merged.is_raw()
        assert _region(PAIR).extents().count() == 1
        assert merged.raw().size == 1
        assert merged.raw().is_raw()
        assert pair.raw().extents().size == 2
        assert not pair.raw().extents().is_raw()
        want = _region(PAIR, raw=True).extents()
        assert want.count() == 2
        _same_ground(pair.raw().extents(), want)
        _same_ground(merged, _region(PAIR).extents())

    def test_corners_of_a_raw_receiver_are_per_row(self, layers):
        """Three overlapping squares: 4 corners merged, 12 raw."""
        row = layers["row"]
        assert row.corners(-90.0).size == 4
        assert row.raw().corners(-90.0).size == 12
        assert _region(ROW, raw=True).corners(-90.0, -90.0).count() == 12
        assert _region(ROW).corners(-90.0, -90.0).count() == 4

    def test_a_read_layer_is_already_raw_rows(self, layers):
        """A read layer's rows are the file's; ``raw()`` is a reference
        over all of them, flagged."""
        pair = layers["pair"]
        assert not pair.is_raw()
        raw = pair.raw()
        assert raw.is_raw()
        assert raw.size == pair.size == 2
        assert int(raw.area().value) == _region(PAIR, raw=True).area() == 200 * U * U
        assert raw.raw().is_raw() and raw.raw().size == 2

    def test_per_row_predicates_read_each_row_alone(self, layers):
        """KLayout raw: both squares inside the big box, one inside the
        12 um box, one interacting with the far box, both under 101 um2."""
        raw = layers["pair"].raw()
        assert raw.inside(layers["big"]).size == 2
        assert raw.inside(layers["small"]).size == 1
        assert raw.interacting(layers["far"]).size == 1
        assert raw.with_area(0.0, 101.0).size == 2
        ref = _region(PAIR, raw=True)
        assert ref.inside(_region([BIG])).count() == 2
        assert ref.inside(_region([SMALL])).count() == 1
        assert ref.interacting(_region([FAR])).count() == 1
        assert ref.with_area(0, 101 * U * U, False).count() == 2

    def test_a_derived_layer_is_clean(self, layers):
        """As in the reference: the selection, the sizing and the
        boolean of a raw layer come back with merged semantics on."""
        raw = layers["pair"].raw()
        assert not raw.inside(layers["big"]).is_raw()
        assert not raw.sized(1.0).is_raw()
        assert not (raw & layers["big"]).is_raw()
        assert not raw.merged().is_raw()
        assert raw.merged().size == 1
        assert int(raw.merged().area().value) == 175 * U * U


class TestSizingARawLayer:
    """Each row sized alone, and the results left unmerged."""

    @pytest.mark.parametrize("d", [1.0, -1.0, -3.0])
    def test_each_row_is_sized_alone(self, layers, d):
        """KLayout raw: two polygons whatever the offset, where the
        clean pair is one at 1 um and -1 um."""
        raw = layers["pair"].raw()
        got = raw.sized(d)
        want = _region(PAIR, raw=True).sized(round(d * U))
        assert got.size == want.count() == 2
        _same_ground(got, want)

    def test_the_clean_pair_is_sized_as_one(self, layers):
        pair = layers["pair"]
        want = _region(PAIR).sized(-1000)
        assert pair.sized(-1.0).size == want.count() == 1
        assert int(pair.sized(-1.0).area().value) == want.area() == 119 * U * U
        assert pair.sized(-3.0).size == 2

    def test_a_zero_offset_leaves_the_rows(self, layers):
        raw = layers["pair"].raw()
        assert raw.sized(0.0).size == 2
        assert layers["pair"].sized(0.0).size == 1


class TestTheState:
    """Where raw travels and where it does not."""

    def test_join_keeps_the_left_operand_s_state(self, layers):
        """Measured on the reference: raw + clean is raw, clean + raw
        is clean."""
        raw, clean = layers["pair"].raw(), layers["big"]
        assert raw.join(clean).is_raw()
        assert not clean.join(raw).is_raw()
        a = _region(PAIR, raw=True) + _region([BIG])
        b = _region([BIG]) + _region(PAIR, raw=True)
        assert (not a.merged_semantics) and b.merged_semantics

    def test_a_select_of_a_raw_layer_is_clean(self, layers):
        raw = layers["pair"].raw()
        assert not raw.select([0]).is_raw()
        assert raw.select([0]).size == 1


class TestTheRefusals:
    """What is not answered rather than answered wrong."""

    def test_a_distance_check_on_a_raw_receiver(self, layers):
        with pytest.raises(NotImplementedError, match="RAW"):
            layers["pair"].raw().width(3.0)
        with pytest.raises(NotImplementedError, match="RAW"):
            layers["pair"].raw().space(3.0)

    def test_a_distance_check_against_a_raw_other(self, layers):
        with pytest.raises(NotImplementedError, match="RAW"):
            layers["big"].separation(layers["pair"].raw(), 1.0)

    def test_an_edge_pair_receiver_is_refused(self, layers):
        pairs = layers["metal"].space(0.5)
        with pytest.raises(TypeError, match="polygon or edge"):
            pairs.raw()

    def test_an_edge_layer_is_taken(self, layers):
        edges = layers["pair"].to_edges()
        assert edges.raw().is_raw()
        assert edges.raw().size == edges.size
