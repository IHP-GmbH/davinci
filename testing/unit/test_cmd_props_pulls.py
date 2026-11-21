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
"""``map_props``, ``remove_props``, ``merge_props`` and the three pulls.

The property trio operates on the columns ``evaluate`` writes -- the
phase-1 clarification made these command-computed annotations, never
``PROPATTR`` -- and each returns a NEW layer, the receiver untouched,
the reference's own contract in-place naming notwithstanding. The
pulls are the relations asked from the other side, pinned against the
reference's own ``pull_*`` on regions in process.
"""

import klayout.db as kdb
import pytest

import davinci


def _sized_boxes(tmp_path, name):
    """Three boxes of widths 1, 2 and 3 um on layer 1/0."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    for i, w in enumerate((1000, 2000, 3000)):       # loop-ok: fixtures
        top.shapes(layout.layer(1, 0)).insert(
            kdb.Box(i * 5000, 0, i * 5000 + w, 1000))
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    return davinci.Layout(path).read_layer(1, 0)


def _annotated(tmp_path, name):
    """The boxes with two written property columns, w and h."""
    layer = _sized_boxes(tmp_path, name)
    out = layer.evaluate("put('w', shape.bbox.width)")
    return out.evaluate("put('h', shape.bbox.height)",
                        keep_properties=True)


class TestMapProps:
    """Rename listed keys; drop the rest; touch nothing."""

    def test_it_renames_and_drops(self, tmp_path):
        layer = _annotated(tmp_path, "mp")
        got = layer.map_props({"w": "width"})
        assert sorted(got._props.names()) == ["width"]
        assert got.selected_if("value('width') > 1.5").size == 2
        assert got.selected_if("value('w') > 0.0").size == 0

    def test_the_receiver_is_untouched(self, tmp_path):
        layer = _annotated(tmp_path, "mpu")
        layer.map_props({"w": "width"})
        assert sorted(layer._props.names()) == ["h", "w"]

    def test_an_unknown_old_key_maps_nothing(self, tmp_path):
        layer = _annotated(tmp_path, "mpn")
        got = layer.map_props({"nope": "x"})
        assert got._props is None or not bool(got._props)

    def test_an_identity_mapping_keeps_the_column(self, tmp_path):
        layer = _annotated(tmp_path, "mpi")
        got = layer.map_props({"w": "w", "h": "hh"})
        assert sorted(got._props.names()) == ["hh", "w"]

    def test_a_non_dict_is_refused(self, tmp_path):
        layer = _annotated(tmp_path, "mpr")
        with pytest.raises(TypeError, match="dict"):
            layer.map_props(["w"])


class TestRemoveProps:
    """Everything gone, receiver untouched."""

    def test_it_drops_every_column(self, tmp_path):
        layer = _annotated(tmp_path, "rp")
        got = layer.remove_props()
        assert got._props is None
        assert got.size == layer.size
        assert sorted(layer._props.names()) == ["h", "w"]

    def test_a_bare_layer_survives_it(self, tmp_path):
        layer = _sized_boxes(tmp_path, "rpb")
        got = layer.remove_props()
        assert got._props is None and got.size == 3


class TestMergeProps:
    """The in-place spelling of merged_props."""

    def test_it_is_merged_props(self, tmp_path):
        layer = _annotated(tmp_path, "mg")
        a = layer.merge_props()
        b = layer.merged_props()
        assert a.size == b.size
        assert int(a.area().value) == int(b.area().value)


class TestThePulls:
    """The other side's shapes, against the reference's own pulls."""

    @staticmethod
    def _pair(tmp_path, name):
        """Two layers and their region twins: a big plate, small bits."""
        layout = kdb.Layout()
        layout.dbu = 0.001
        top = layout.create_cell("TOP")
        r1, r2 = kdb.Region(), kdb.Region()
        for lay, box in ((1, kdb.Box(0, 0, 3000, 3000)),
                         (2, kdb.Box(500, 500, 1000, 1000)),
                         (2, kdb.Box(2500, 2500, 3500, 3500)),
                         (2, kdb.Box(9000, 0, 9500, 500))):
            top.shapes(layout.layer(lay, 0)).insert(box)
            (r1 if lay == 1 else r2).insert(box)
        path = str(tmp_path / f"{name}.gds")
        layout.write(path)
        opened = davinci.Layout(path)
        return (opened.read_layer(1, 0), opened.read_layer(2, 0),
                r1, r2)

    @staticmethod
    def _rows(layer):
        """A davinci selection as a set of bbox tuples."""
        x, y, sizes, _ = layer.row_vertices()
        out, off = set(), 0
        for n in [int(v) for v in sizes]:            # loop-ok: rows
            xs = [int(x[off + i]) for i in range(n)]
            ys = [int(y[off + i]) for i in range(n)]
            out.add((min(xs), min(ys), max(xs), max(ys)))
            off += n
        return out

    @staticmethod
    def _kl_rows(region):
        """A KLayout region as the same set."""
        return {(p.bbox().left, p.bbox().bottom, p.bbox().right,
                 p.bbox().top)
                for p in region.each()}              # loop-ok: rows

    def test_pull_interacting_matches_the_reference(self, tmp_path):
        a, b, r1, r2 = self._pair(tmp_path, "pi")
        got = a.pull_interacting(b)
        want = r1.pull_interacting(r2)
        assert self._rows(got) == self._kl_rows(want)
        assert len(self._kl_rows(want)) == 2         # inside + straddle

    def test_pull_overlapping_matches_the_reference(self, tmp_path):
        a, b, r1, r2 = self._pair(tmp_path, "po")
        got = a.pull_overlapping(b)
        want = r1.pull_overlapping(r2)
        assert self._rows(got) == self._kl_rows(want)

    def test_pull_inside_matches_the_reference(self, tmp_path):
        a, b, r1, r2 = self._pair(tmp_path, "pin")
        got = a.pull_inside(b)
        want = r1.pull_inside(r2)
        assert self._rows(got) == self._kl_rows(want)
        assert len(self._kl_rows(want)) == 1         # the inner box only

    def test_the_pull_answers_in_the_other_layers_kind(self, tmp_path):
        """Pulled edges come back as edges -- the reference's result
        class is the other's."""
        a, b, _r1, _r2 = self._pair(tmp_path, "pk")
        got = a.pull_interacting(b.to_edges())
        assert got.lay_type in ("edge", "edge_ref")

    def test_an_empty_other_pulls_nothing(self, tmp_path):
        a, b, _r1, _r2 = self._pair(tmp_path, "pe")
        assert a.pull_interacting(b.select([])).size == 0
