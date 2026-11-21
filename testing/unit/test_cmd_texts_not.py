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
"""``texts_not`` -- the labels NOT matching, ``texts``' complement.

One grammar, two verdicts: the reference's ``_texts_impl(true, ...)``
is ``texts`` with the selection inverted, and the shared parse here
makes drift impossible. The complement is over the receiver's own
rows, so the two halves partition the labels under every pattern
spelling -- glob, literal, bare string -- and under both output modes.
"""

import klayout.db as kdb
import pytest

import davinci


def _labels(tmp_path, name, texts):
    """A layout with the given labels on layer 5/0, read back."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    lay = layout.layer(5, 0)
    for i, value in enumerate(texts):                # loop-ok: fixtures
        top.shapes(lay).insert(kdb.Text(value, kdb.Trans(
            kdb.Vector(i * 1000, 0))))
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    return davinci.Layout(path).read_labels(5, 0)


def _values(layer):
    """The selection's label strings, sorted."""
    return sorted(layer.text_array.text)


NAMES = ["VDD", "VSS", "VDDA", "CLK", "clk2"]


class TestTheComplement:
    """texts and texts_not partition the rows, every spelling."""

    @pytest.mark.parametrize("pattern", ["VDD", "VDD*", "*", "CLK",
                                         "nope"],
                             ids=lambda p: p)
    def test_the_two_halves_partition(self, tmp_path, pattern):
        layer = _labels(tmp_path, "part", NAMES)
        keep = layer.texts(pattern)
        drop = layer.texts_not(pattern)
        assert keep.size + drop.size == layer.size
        assert sorted(_values(keep) + _values(drop)) == sorted(NAMES)

    def test_the_glob_inverts_exactly(self, tmp_path):
        layer = _labels(tmp_path, "glob", NAMES)
        got = layer.texts_not("VDD*")
        assert _values(got) == ["CLK", "VSS", "clk2"]

    def test_the_literal_inverts_exactly(self, tmp_path):
        """text() escapes the glob: 'VDD*' literal matches nothing."""
        layer = _labels(tmp_path, "lit", NAMES)
        got = layer.texts_not(davinci.text("VDD*"))
        assert got.size == layer.size
        narrowed = layer.texts_not(davinci.text("VDD"))
        assert _values(narrowed) == ["CLK", "VDDA", "VSS", "clk2"]

    def test_the_bare_call_selects_nothing(self, tmp_path):
        """No pattern matches everything, so the complement is empty."""
        layer = _labels(tmp_path, "bare", NAMES)
        assert layer.texts_not().size == 0
        assert layer.texts().size == layer.size

    def test_as_boxes_makes_markers_of_the_complement(self, tmp_path):
        layer = _labels(tmp_path, "box", NAMES)
        got = layer.texts_not("V*", davinci.as_boxes)
        assert got.lay_type == "polygon"
        assert got.size == 2                 # CLK and clk2


class TestRefusals:
    """The shared grammar's refusals, on this half too."""

    def test_a_second_pattern_is_refused(self, tmp_path):
        layer = _labels(tmp_path, "two", NAMES)
        with pytest.raises(TypeError, match="one pattern"):
            layer.texts_not("a", "b")

    def test_as_dots_is_refused_for_the_measured_reason(self, tmp_path):
        layer = _labels(tmp_path, "dots", NAMES)
        with pytest.raises(NotImplementedError, match="as_dots"):
            layer.texts_not("V*", davinci.as_dots)

    def test_a_polygon_receiver_is_refused(self, tmp_path):
        layer = _labels(tmp_path, "poly", NAMES)
        host = layer.layout.read_layer(5, 0)
        with pytest.raises(TypeError):
            host.texts_not("V*")
