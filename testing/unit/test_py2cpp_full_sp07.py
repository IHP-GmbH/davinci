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
"""Frame-aware selection and expression dispatch: routing around native kernels, against flat answers.

The SP07 bodies decide a route from the layer's own state and hand each step to one compiled call:
the frames come from the placement tree (``facade_invariant``, ``frames_of_variants``), the length
window from ``with_length``, the merge route from ``flatness.route``. A deep answer equals the flat
twin's; the bodies no public path reaches (``_frame_filter``, ``_check_other``, ``_routed_edges``)
stay unreached.
"""

from fractions import Fraction

import numpy as np
import pytest

import _gdsgen as G
import davinci
import test_deep_frame_classes as frames
from davinci._command_bodies import checks as check_bodies
from davinci._command_bodies import selects as select_bodies


@pytest.fixture
def unreached(monkeypatch):
    """Make the bodies with no public caller fail if one is reached."""
    def refuse(*args, **kwargs):
        raise AssertionError("an unreached SP07 body ran")

    monkeypatch.setattr(select_bodies, "_frame_filter", refuse)
    monkeypatch.setattr(check_bodies.DistanceChecksMixin, "_check_other", refuse)
    monkeypatch.setattr(select_bodies.RowSelectsMixin, "_routed_edges", refuse)


@pytest.mark.parametrize("transform", frames._TRANSFORMS)
@pytest.mark.parametrize("name,bounds", [("with_area", (1.5, 5.0)), ("without_perimeter", (5.0, 10.0)),
                                         ("with_bbox_max", (1.5, 3.0)), ("with_holes", (1,)),
                                         ("without_holes", (1,))])
def test_a_deep_selection_equals_its_flat_twin(tmp_path, transform, name, bounds, unreached):
    layer = frames._layer(tmp_path, transform)
    got = getattr(layer, name)(*bounds)
    want = getattr(frames._flat(layer), name)(*bounds)
    assert frames._polygons(got) == frames._polygons(want)


def boxes(tmp_path):
    """A flat layer of boxes whose edges are 2 and 3 um long (dbu 1 nm)."""
    shapes = b"".join(G.boundary(1, 0, [(x, 0), (x + 2000, 0), (x + 2000, 3000), (x, 3000)])
                      for x in (0, 5000, 10000))
    path = tmp_path / "boxes.gds"
    path.write_bytes(G.library(G.structure("TOP", shapes)))
    return davinci.Layout(str(path)).read_layer(1, 0)


def lengths(edges):
    """The sorted edge lengths of an axis-parallel edge answer, in dbu."""
    array = edges.edge_array
    x1, y1, x2, y2 = (np.asarray(getattr(array, name)).astype(np.int64) for name in ("x1", "y1", "x2", "y2"))
    return sorted((np.abs(x2 - x1) + np.abs(y2 - y1)).tolist())


@pytest.mark.parametrize("comparison,window", [
    (lambda length: length > 2, (Fraction(2001, 1000), None)),
    (lambda length: length >= 2, (Fraction(2), None)),
    (lambda length: length < 3, (None, Fraction(3))),
    (lambda length: length <= 2, (None, Fraction(2001, 1000)))])
def test_a_length_expression_is_its_exact_window(tmp_path, comparison, window, unreached):
    layer = boxes(tmp_path)
    got = layer.drc(comparison(davinci.length))
    want = layer.to_edges().with_length(*window)
    assert lengths(got) == lengths(want) and lengths(got)


def test_an_unequal_length_is_the_union_of_both_sides(tmp_path, unreached):
    layer = boxes(tmp_path)
    got = layer.drc(davinci.length != 2)
    edges = layer.to_edges()
    want = edges.with_length(None, Fraction(2)).join(edges.with_length(Fraction(2001, 1000), None))
    assert lengths(got) == lengths(want) == [3000] * 6


def test_the_merge_route_follows_the_ratio(tmp_path):
    deep = frames._layer(tmp_path, (2.0, None, False))
    assert deep.merge_route == "deep"
    assert frames._flat(deep).merge_route == "flat"
    with pytest.raises(TypeError, match="^layer 1/0 is a 'polygon_ref' layer, not 'polygon'$"):
        deep.select(list(range(deep.size))).merge_route
    with pytest.raises(TypeError):
        deep.to_edges().merge_route


def test_the_two_layer_checks_never_reach_the_unrouted_bodies(tmp_path, unreached):
    layer = boxes(tmp_path)
    assert layer.space(3.5).size > 0 and layer.space(2.5).size == 0
    assert layer.separation(layer, 3.5).size >= 0
    assert layer.enclosing(layer, 0.5).size >= 0
