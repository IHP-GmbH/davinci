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
"""``if_all`` / ``if_any`` / ``if_none`` and the ``foreign`` operand.

THE MEASUREMENT THAT SETTLED THE SPELLING IS THE FIRST TEST: two
overlapping rows, each satisfying exactly one condition -- the
geometric ``&`` emits their overlap fragment where the reference's
per-primary-shape ``if_all`` answers EMPTY. The commands are therefore
ROW-SET algebra over selections, whole shapes always; a condition
that is not a selection of the receiver -- a check's edge pairs above
all -- attributes to shapes BY CONTACT, its own result kind tested
for emptiness exactly as the reference tests it. ``foreign`` rides the separation check into the
isolated scanner -- the one scanner that already excludes each shape
from its own intruders -- and refuses everywhere else BY NAME.
"""

import klayout.db as kdb
import pytest

import davinci


def _written(tmp_path, name, boxes, raw=True):
    """Write boxes to a GDS; return davinci's layer -- its rows AS DRAWN
    (``raw()``) unless ``raw=False``, since P and Q overlap and are one
    polygon to every command on a plain read."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    for box in boxes:                                # loop-ok: fixtures
        top.shapes(layout.layer(1, 0)).insert(box)
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    layer = davinci.Layout(path).read_layer(1, 0)
    return layer.raw() if raw else layer


def _rows(layer):
    """A davinci selection as a set of bbox tuples."""
    x, y, sizes, _ = layer.row_vertices()
    out, off = set(), 0
    for n in [int(v) for v in sizes]:                # loop-ok: rows
        xs = [int(x[off + i]) for i in range(n)]
        ys = [int(y[off + i]) for i in range(n)]
        out.add((min(xs), min(ys), max(xs), max(ys)))
        off += n
    return out


#: P wide-short, Q narrow-tall overlapping P, R far and small.
BOXES = [kdb.Box(0, 0, 2000, 500), kdb.Box(800, -1000, 1200, 2000),
         kdb.Box(9000, 0, 9400, 400)]


class TestTheMeasurementThatSettledIt:
    """The fragment case: & is wrong, rows are right."""

    def test_the_geometric_and_would_fragment(self, tmp_path):
        layer = _written(tmp_path, "frag", BOXES)
        sel_a = layer.with_bbox_width(1.5, None)     # P only
        sel_b = layer.with_bbox_height(2.5, None)    # Q only
        geo = sel_a & sel_b
        assert int(geo.area().value) == 200000       # the fragment
        got = layer.if_all(sel_a, sel_b)
        assert got.size == 0                         # the true answer


class TestTheTrio:
    """Whole-shape set algebra, every mode."""

    def test_if_all_is_the_intersection(self, tmp_path):
        layer = _written(tmp_path, "all", BOXES)
        wide = layer.with_bbox_width(0.3, None)      # P, Q, R
        short = layer.with_bbox_height(None, 0.6)    # P, R
        got = layer.if_all(wide, short)
        assert _rows(got) == _rows(short)
        assert got.size == 2

    def test_if_any_is_the_union(self, tmp_path):
        layer = _written(tmp_path, "any", BOXES)
        tall = layer.with_bbox_height(2.5, None)     # Q
        tiny = layer.with_area(None, 0.2)            # R
        got = layer.if_any(tall, tiny)
        assert got.size == 2
        assert _rows(got) == _rows(tall) | _rows(tiny)

    def test_if_none_is_the_complement(self, tmp_path):
        layer = _written(tmp_path, "none", BOXES)
        tall = layer.with_bbox_height(2.5, None)     # Q
        got = layer.if_none(tall)
        assert got.size == 2
        assert _rows(got) == _rows(layer) - _rows(tall)

    def test_three_conditions_compose(self, tmp_path):
        layer = _written(tmp_path, "three", BOXES)
        a = layer.with_bbox_width(0.3, None)         # all three
        b = layer.with_bbox_height(None, 0.6)        # P, R
        c = layer.with_area(None, 0.2)               # R
        assert layer.if_all(a, b, c).size == 1
        assert layer.if_any(a, b, c).size == 3
        assert layer.if_none(a, b, c).size == 0

    def test_no_conditions_answer_the_extremes(self, tmp_path):
        """if_all of nothing keeps all; if_any of nothing keeps none."""
        layer = _written(tmp_path, "empty", BOXES)
        assert layer.if_all().size == layer.size
        assert layer.if_any().size == 0
        assert layer.if_none().size == layer.size

    def test_a_reference_receiver_translates_row_ids(self, tmp_path):
        """Conditions carry base-store ids; a ref receiver maps them."""
        layer = _written(tmp_path, "ref", BOXES)
        sub = layer.select([0, 1]).raw()             # P and Q, as drawn
        cond = layer.with_bbox_width(1.5, None)      # P by base id
        got = sub.if_all(cond)
        assert _rows(got) == {(0, 0, 2000, 500)}

    def test_whole_shapes_props_survive(self, tmp_path):
        """The rows come back as references: identity, not geometry."""
        layer = _written(tmp_path, "props", BOXES)
        ann = layer.evaluate("put('w', shape.bbox.width)")
        sel = ann.selected_if("value('w') > 1.5")
        got = ann.if_all(sel)
        assert got.selected_if("value('w') > 1.5").size == got.size == 1


class TestConditionKinds:
    """Row identity for the receiver's own selections; contact for
    everything else; a refusal only for what is not a layer at all."""

    def test_another_layers_content_attributes_by_contact(self, tmp_path):
        """A condition layer that is not a selection of the receiver
        satisfies the shapes it TOUCHES -- its row ids are never
        read, so there is nothing to misread."""
        layout = kdb.Layout()
        layout.dbu = 0.001
        top = layout.create_cell("TOP")
        for box in BOXES:                            # loop-ok: fixtures
            top.shapes(layout.layer(1, 0)).insert(box)
        top.shapes(layout.layer(2, 0)).insert(kdb.Box(1900, 400,
                                                      2600, 900))
        path = str(tmp_path / "at.gds")
        layout.write(path)
        opened = davinci.Layout(path)
        layer = opened.read_layer(1, 0).raw()
        other = opened.read_layer(2, 0)
        got = layer.if_any(other)
        assert _rows(got) == {(0, 0, 2000, 500)}     # touches P only

    def test_a_foreign_selection_is_refused(self, tmp_path):
        """A selection over a DIFFERENT layer is refused by all three
        commands, not answered empty: row ids are receiver-relative,
        so a foreign reference's ids number the other layer's rows
        and an empty answer would be indistinguishable from a
        legitimate "nothing matched"."""
        layout = kdb.Layout()
        layout.dbu = 0.001
        top = layout.create_cell("TOP")
        for box in BOXES:                            # loop-ok: fixtures
            top.shapes(layout.layer(1, 0)).insert(box)
        top.shapes(layout.layer(2, 0)).insert(kdb.Box(0, 0,
                                                      2000, 500))
        path = str(tmp_path / "fs.gds")
        layout.write(path)
        opened = davinci.Layout(path)
        layer = opened.read_layer(1, 0).raw()
        other = opened.read_layer(2, 0)
        foreign_sel = other.select([0])
        assert foreign_sel.is_ref and foreign_sel.size == 1
        with pytest.raises(TypeError, match="receiver-relative"):
            layer.if_any(foreign_sel)
        with pytest.raises(TypeError, match="receiver-relative"):
            layer.if_all(foreign_sel)
        with pytest.raises(TypeError, match="receiver-relative"):
            layer.if_none(foreign_sel)
        # the control: the receiver's own selection still selects,
        # and the SAME geometry as owned rows still attributes.
        own = layer.select([0])
        assert layer.if_any(own).size == 1
        assert layer.if_any(other).size >= 1

    def test_a_non_layer_is_refused(self, tmp_path):
        layer = _written(tmp_path, "nl", BOXES)
        with pytest.raises(TypeError, match="attribute by contact"):
            layer.if_any(7)


class TestForeign:
    """The operand where the scanner exists; the named gap elsewhere."""

    def test_separation_against_foreign_is_the_isolated_scanner(
            self, tmp_path):
        layer = _written(tmp_path, "sep", [
            kdb.Box(0, 0, 1000, 1000), kdb.Box(1200, 0, 2200, 1000),
            kdb.Box(9000, 0, 9400, 400)])
        merged = layer.merged()
        got = merged.separation(davinci.foreign, 0.3)
        want = merged.isolated(0.3)
        assert got.size == want.size == 1
        region = kdb.Region()
        for box in (kdb.Box(0, 0, 1000, 1000),
                    kdb.Box(1200, 0, 2200, 1000),
                    kdb.Box(9000, 0, 9400, 400)):    # loop-ok: fixtures
            region.insert(box)
        assert region.isolated_check(300).count() == 1

    def test_the_option_reaches_the_scanner(self, tmp_path):
        layer = _written(tmp_path, "opt", [
            kdb.Box(0, 0, 1000, 1000), kdb.Box(1200, 0, 2200, 1000)])
        merged = layer.merged()
        eu = merged.separation(davinci.foreign, 0.3)
        pj = merged.separation(davinci.foreign, 0.3, davinci.projection)
        assert eu.size >= pj.size            # metrics still discriminate
        assert eu.size == 1

    def test_enclosing_against_foreign_refuses_by_name(self, tmp_path):
        layer = _written(tmp_path, "enc", BOXES)
        with pytest.raises(TypeError, match="foreign scheme"):
            layer.enclosing(davinci.foreign, 0.1)
        with pytest.raises(TypeError, match="self-exclusion"):
            layer.overlap(davinci.foreign, 0.1)


class TestAttributedConditions:
    """Check-result conditions, the V4.c1 mechanism pinned.

    The reference's ``if_any`` tests the condition's OWN RESULT KIND
    for emptiness -- a ZERO-AREA edge pair is a real edge pair and
    satisfies it. A deck's V4.c1 miss happened one level up: a port
    projected the pairs to polygons first, and a zero-width enclosure
    has edge pairs and no polygons. These rows pin the command-level
    guarantee that if_any never inherits that collapse.
    """

    @staticmethod
    def _flush_via(tmp_path, name):
        """A via FLUSH to its metal on one side: enclosure zero.

        Returns
        -------
        tuple
            ``(via layer, metal layer)`` -- via (0,0,1000,1000),
            metal (0,-500,1500,1500): the via's LEFT edge lies exactly
            on the metal's, so ``enclosed`` reports one pair of
            coincident full-length edges and zero area.
        """
        layout = kdb.Layout()
        layout.dbu = 0.001
        top = layout.create_cell("TOP")
        top.shapes(layout.layer(1, 0)).insert(kdb.Box(0, 0, 1000, 1000))
        top.shapes(layout.layer(2, 0)).insert(kdb.Box(0, -500,
                                                      1500, 1500))
        path = str(tmp_path / f"{name}.gds")
        layout.write(path)
        opened = davinci.Layout(path)
        return opened.read_layer(1, 0), opened.read_layer(2, 0)

    def test_a_zero_area_edge_pair_satisfies_if_any(self, tmp_path):
        """The commissioned fixture: the only qualifying condition
        yields a zero-area pair, and the via IS selected."""
        via, metal = self._flush_via(tmp_path, "flush")
        pairs = via.enclosed(metal, 0.005)
        assert pairs.size == 1               # the pair exists
        got = via.if_any(pairs)
        assert got.size == 1                 # the via is selected

    def test_the_polygon_projection_would_have_missed_it(self, tmp_path):
        """The port's own mistake, held up as the contrast."""
        via, metal = self._flush_via(tmp_path, "proj")
        pairs = via.enclosed(metal, 0.005)
        as_polys = pairs.polygons()
        assert as_polys.size == 0            # the collapse
        assert via.if_any(pairs).size == 1   # and the guarantee

    def test_an_empty_check_result_satisfies_nothing(self, tmp_path):
        """The baseline: a check that fires nowhere selects nothing."""
        via, metal = self._flush_via(tmp_path, "clean")
        far = via.width(0.0001)              # nothing this narrow
        assert far.size == 0
        assert via.if_any(far).size == 0

    def test_mixed_selection_and_result_conditions(self, tmp_path):
        """A row selection and an edge-pair result compose in one call."""
        via, metal = self._flush_via(tmp_path, "mix")
        pairs = via.enclosed(metal, 0.005)
        sel = via.with_area(0.9, 1.1)        # the via row
        assert via.if_all(sel, pairs).size == 1
        empty_sel = via.with_area(50.0, 60.0)
        assert via.if_all(empty_sel, pairs).size == 0


class TestTheMergedSemanticsReceiver:
    """On a plain read the receiver's rows are its MERGED polygons."""

    def test_conditions_name_the_merged_polygons(self, tmp_path):
        # P and Q overlap and are ONE polygon to every command, so the
        # width P alone has and the height Q alone has are met by the
        # same merged row, and only R is left to the complement.
        layer = _written(tmp_path, "merged", BOXES, raw=False)
        wide = layer.with_bbox_width(1.5, None)
        tall = layer.with_bbox_height(2.5, None)
        assert _rows(layer.if_all(wide, tall)) == {(0, -1000, 2000, 2000)}
        assert _rows(layer.if_none(wide)) == {(9000, 0, 9400, 400)}

    def test_a_row_selection_of_the_rows_as_drawn_is_refused(self, tmp_path):
        """``select`` numbers the rows as drawn, a command's selection
        the merged polygons; the two row spaces do not meet, and the
        refusal says which mistake was made."""
        layer = _written(tmp_path, "drawn", BOXES, raw=False)
        with pytest.raises(TypeError, match="as drawn"):
            layer.if_any(layer.select([0]))
