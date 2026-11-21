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
"""``select_if``, ``split_if`` and ``select_props`` -- the expression trio.

``select_if`` is ``selected_if`` under the reference's in-place name
(the ``select_inside`` ruling); ``split_if`` answers both halves as the
documented tuple, a ``skip``-ped row landing with the rejected because
it was not selected; ``select_props`` returns a NEW layer whose
property store keeps only the named columns -- the reference's own
contract, in-place naming notwithstanding, and its empty call removes
every property (measured on ``filter_properties([])``).
"""

import klayout.db as kdb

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


def _widths(layer):
    """The selection's bbox widths, sorted, in dbu."""
    x, _y, sizes, _ = layer.row_vertices()
    out, off = [], 0
    for n in [int(v) for v in sizes]:                # loop-ok: rows
        xs = [int(x[off + i]) for i in range(n)]
        out.append(max(xs) - min(xs))
        off += n
    return sorted(out)


class TestSelectIf:
    """The alias, and the predicate actually selecting."""

    def test_it_is_selected_if(self, tmp_path):
        layer = _sized_boxes(tmp_path, "alias")
        a = layer.select_if("shape.bbox.width > 1.5")
        b = layer.selected_if("shape.bbox.width > 1.5")
        assert _widths(a) == _widths(b) == [2000, 3000]

    def test_variables_reach_the_predicate(self, tmp_path):
        layer = _sized_boxes(tmp_path, "vars")
        tight = layer.select_if("shape.bbox.width > thr",
                                {"thr": 2.5})
        loose = layer.select_if("shape.bbox.width > thr",
                                {"thr": 0.5})
        assert _widths(tight) == [3000]
        assert _widths(loose) == [1000, 2000, 3000]


class TestSplitIf:
    """The documented tuple, partitioning every row."""

    def test_the_two_halves_partition(self, tmp_path):
        layer = _sized_boxes(tmp_path, "split")
        kept, rejected = layer.split_if("shape.bbox.width > 1.5")
        assert _widths(kept) == [2000, 3000]
        assert _widths(rejected) == [1000]
        assert kept.size + rejected.size == layer.size

    def test_the_kept_half_is_selected_if(self, tmp_path):
        layer = _sized_boxes(tmp_path, "half")
        kept, _rejected = layer.split_if("shape.bbox.width == 2.0")
        assert _widths(kept) == _widths(
            layer.selected_if("shape.bbox.width == 2.0"))

    def test_a_skipped_row_lands_with_the_rejected(self, tmp_path):
        """skip removes a row from the kept half, never from the
        layer: the split still accounts for every row."""
        layer = _sized_boxes(tmp_path, "skip")
        kept, rejected = layer.split_if(
            "skip(shape.bbox.width < 1.5); shape.bbox.width > 0.5")
        assert _widths(kept) == [2000, 3000]
        assert _widths(rejected) == [1000]

    def test_an_always_false_predicate_rejects_all(self, tmp_path):
        layer = _sized_boxes(tmp_path, "false")
        kept, rejected = layer.split_if("shape.bbox.width > 99.0")
        assert kept.size == 0 and rejected.size == layer.size

    def test_an_empty_receiver_splits_into_empties(self, tmp_path):
        layer = _sized_boxes(tmp_path, "empty")
        kept, rejected = layer.select([]).split_if(
            "shape.bbox.width > 1.0")
        assert kept.size == rejected.size == 0


class TestSelectProps:
    """Keep the named columns; the receiver stays whole."""

    @staticmethod
    def _annotated(tmp_path, name):
        """The boxes with two written property columns, w and h."""
        layer = _sized_boxes(tmp_path, name)
        out = layer.evaluate("put('w', shape.bbox.width)")
        return out.evaluate("put('h', shape.bbox.height)",
                            keep_properties=True)

    def test_it_keeps_only_the_named_column(self, tmp_path):
        layer = self._annotated(tmp_path, "keep")
        got = layer.select_props("w")
        assert sorted(got._props.names()) == ["w"]
        assert got.size == layer.size

    def test_a_list_flattens_as_the_reference_flattens(self, tmp_path):
        layer = self._annotated(tmp_path, "flat")
        got = layer.select_props(["w", "h"])
        assert sorted(got._props.names()) == ["h", "w"]

    def test_the_empty_call_removes_every_property(self, tmp_path):
        """The reference's filter_properties([]) reading, measured."""
        layer = self._annotated(tmp_path, "none")
        got = layer.select_props()
        assert got._props is None or not bool(got._props)

    def test_the_receiver_is_not_modified(self, tmp_path):
        layer = self._annotated(tmp_path, "orig")
        layer.select_props("w")
        assert sorted(layer._props.names()) == ["h", "w"]

    def test_a_name_nothing_carries_selects_nothing(self, tmp_path):
        layer = self._annotated(tmp_path, "nada")
        got = layer.select_props("nope")
        assert got._props is None or not bool(got._props)

    def test_the_kept_column_still_answers_predicates(self, tmp_path):
        """The surviving column is live, and the dropped one is gone:
        a predicate over it selects nothing, the NaN rule."""
        layer = self._annotated(tmp_path, "live")
        got = layer.select_props("w")
        assert got.selected_if("value('w') > 1.5").size == 2
        assert got.selected_if("value('h') > 0.5").size == 0
