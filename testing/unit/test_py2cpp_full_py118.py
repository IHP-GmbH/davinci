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
"""``_attr``: the dotted shape access, pinned as the interface lookup it is (kept in Python)."""

from collections.abc import Mapping

import numpy as np
import pytest

import davinci
from davinci import _kernel
from davinci.evaluate import _Shape
from davinci.expressions import Context, ExpressionError, _attr, _spell
from test_cpproute_distance import write_scene

MEASURES = ["area", "perimeter", "holes", "bbox.width", "bbox.height"]


def shape_node(*words):
    node = ("name", "shape")
    for word in words:
        node = ("attr", node, word)
    return node


class Watching(Mapping):
    """A mapping that records the order in which it is asked."""

    def __init__(self, columns):
        self.columns, self.asked = columns, []

    def __contains__(self, key):
        self.asked.append(("in", key))
        return key in self.columns

    def __getitem__(self, key):
        self.asked.append(("get", key))
        return self.columns[key]

    def __iter__(self):
        self.asked.append(("iter",))
        return iter(self.columns)

    def __len__(self):
        return len(self.columns)


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """The distance differentials' scene."""
    return write_scene(str(tmp_path_factory.mktemp("py118") / "scene.gds"))


def test_a_plain_mapping_is_asked_once_for_membership_then_once_for_the_column():
    column = np.arange(3.0)
    shape = Watching({"area": column, "bbox.width": column + 1})
    context = Context(3, shape=shape)
    for native in (False, True):
        shape.asked.clear()
        assert _attr(shape_node("area"), context, native=native) is column
        assert shape.asked == [("in", "area"), ("get", "area")]
    assert _attr(shape_node("bbox", "width"), context)[0] == 1.0


@pytest.mark.parametrize("key", MEASURES)
def test_a_layer_shape_answers_the_native_column_or_its_export(scene, key):
    layer = davinci.Layout(scene).read_layer(1, 0).merged()
    context = Context(layer.size, shape=_Shape(layer))
    node = shape_node(*key.split("."))
    column = _attr(node, context, native=True)
    assert isinstance(column, _kernel._PinnedColumn) and _attr(node, context, native=True) is column
    exported = _attr(node, context)
    assert isinstance(exported, np.ndarray) and exported.tolist() == np.asarray(_kernel.port_p4_measure(layer, key)).tolist()
    assert isinstance(_attr(node, Context(layer.size, shape=dict(zip(MEASURES, [exported] * 5))), native=True), np.ndarray)


def test_the_refusals_keep_their_text_and_measure_nothing():
    context = Context(2, shape=_Shape(None))
    have = ["shape." + key for key in sorted(MEASURES)]
    cases = [
        (shape_node("volume"), f"shape.volume is not a measurement this engine provides -- have {have}"),
        (shape_node("bbox"), f"shape.bbox is not a measurement this engine provides -- have {have}"),
        (shape_node("area", "x"), f"shape.area.x is not a measurement this engine provides -- have {have}"),
        (("attr", ("name", "other"), "area"), "other.area is not something this expression language provides"),
        (("attr", ("attr", ("name", "a"), "b"), "c"), "a.b.c is not something this expression language provides"),
        (("attr", ("call", "value", [("str", "p")]), "area"), "that expression is not something this expression language provides"),
    ]
    for node, text in cases:
        for native in (False, True):
            with pytest.raises(ExpressionError) as caught:
                _attr(node, context, native=native)
            assert type(caught.value) is ExpressionError and str(caught.value) == text


def test_the_spelling_of_a_node():
    assert _spell(shape_node("bbox", "width")) == "shape.bbox.width"
    assert _spell(("call", "value", [])) == "that expression"
