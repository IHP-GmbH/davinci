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
"""Native selections, text labels, pair filters and small scalar reductions."""
import numpy as np
import pytest

import _gdsgen as g
import davinci
from davinci import _kernel
from davinci.arrays import EdgePairArray
from davinci.cpproute import CppLayer
from davinci.layer import Layer
from davinci.settings import settings
from test_port_p3_filters import fixture, refused, rings_of

from _frozen import Frozen

# The preserved (1.2.0) bodies' answers on these inputs, frozen (see _frozen).
FROZEN = Frozen(__file__)


def _matches(request, got):
    """Whether a native answer equals the preserved body's frozen answer."""
    got, want = FROZEN.expect(request, got)
    return got == want


@pytest.fixture(autouse=True)
def host():
    before = settings.device, settings.flat_ratio_force_flattening
    settings.device, settings.flat_ratio_force_flattening = "cpu", 0.0
    yield
    settings.device, settings.flat_ratio_force_flattening = before


def checked(monkeypatch):
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    monkeypatch.setattr(CppLayer, "_cpp_interface", refused)
    from davinci._command_bodies.splitsel import SelectSplitMixin
    monkeypatch.setattr(SelectSplitMixin, "_if_rows", refused)


@pytest.mark.parametrize("deep", [False, True])
def test_native_scalars_keep_raw_counts(tmp_path, monkeypatch, deep):
    path = fixture(tmp_path, deep)
    a = davinci.Layout(path).read_layer(1, 0)
    checked(monkeypatch)
    repeat = 8 if deep else 1
    assert a.count() == 3*repeat
    assert a.hier_count() == 3
    assert a.multiplicity_totals() == (3*repeat, 7500000*repeat)
    assert a.area().value == 3750000*repeat
    assert a.perimeter().value == 14162*repeat
    assert not a.is_empty()
    assert a.with_area(100, None).is_empty()


@pytest.mark.parametrize("expression,variables", [
    ("value('A') >= 2", None), ("A == threshold", {"threshold": 2}),
    ("value('absent') == 0", None), ("!(A < 2) && A < 3", None),
    ("A < 2 || A > 2", None), ("var x = A * 2; x >= 4", None),
    ("A < 2 ? 1 : 0", None), ("skip(A == 2); 1", None),
    ("scales(\"shape.area > 1\")", None),
    ("shape.bbox.width >= 1 && shape.perimeter > 4", None),
    ("value('S') == 'yes'", None), ("shape.holes == 0", None),
])
def test_expression_values_and_properties_match_oracle(request, tmp_path, monkeypatch, expression, variables):
    path = fixture(tmp_path, False)
    from davinci.props import Props
    a = davinci.Layout(path).read_layer(1, 0).raw()
    a._props = Props(3)
    a._props.put("A", np.array([1., 2., 3.]))
    a._props.put("S", np.array(["yes", "no", None], dtype=object))
    checked(monkeypatch)
    from davinci import expressions
    monkeypatch.setattr(expressions, "_eval", refused)
    result = a.selected_if(expression, variables)
    assert _matches(request, rings_of(result))
    assert "A" in result.props


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("mode,expected", [("if_all", [1]), ("if_any", [0, 1, 2]), ("if_none", [])])
def test_conditions_use_original_row_identity(tmp_path, monkeypatch, deep, mode, expected):
    a = davinci.Layout(fixture(tmp_path, deep)).read_layer(1, 0).raw()
    left, right = a.select([0, 1]), a.select([1, 2])
    checked(monkeypatch)
    answer = getattr(a, mode)(left, right)
    if deep:
        assert answer.count() == len(expected)*8
    else:
        assert answer.index_ref.tolist() == expected


@pytest.mark.parametrize("raw", [False, True])
def test_deep_conditions_use_placed_filter_identities(tmp_path, monkeypatch, raw):
    a = davinci.Layout(fixture(tmp_path, True)).read_layer(1, 0)
    a = a.raw() if raw else a
    checked(monkeypatch)
    left, right = a.with_area(1, None), a.with_area(None, 1.5)
    assert a.if_all(left, right).count() == 8
    assert a.if_any(left, right).count() == 24
    assert a.if_none(left, right).count() == 0
    assert a.if_all().count() == a.if_none().count() == 24
    assert a.if_any().count() == 0


@pytest.mark.parametrize("deep", [False, True])
def test_predicate_alias_keeps_native_stored_rows(tmp_path, monkeypatch, deep):
    a = davinci.Layout(fixture(tmp_path, deep)).read_layer(1, 0)
    checked(monkeypatch)
    from davinci import expressions
    monkeypatch.setattr(expressions, "_eval", refused)
    assert a.select_if("shape.area > bound", {"bound": 1}).count() == (8 if deep else 1)


def test_drawn_conditions_are_distinguished_from_merged_rows(tmp_path, monkeypatch):
    a = davinci.Layout(fixture(tmp_path, False)).read_layer(1, 0)
    checked(monkeypatch)
    with pytest.raises(TypeError, match="as drawn"):
        a.if_any(a.select([0]))


@pytest.mark.parametrize("raw", [False, True])
def test_condition_contacts_keep_zero_area_edge_pairs(tmp_path, monkeypatch, raw):
    a = davinci.Layout(fixture(tmp_path, False)).read_layer(1, 0)
    a = a.raw() if raw else a
    coordinates = np.array([[0, 0, 0, 1000, 0, 0, 0, 1000]], dtype=np.int32)
    marker = Layer.from_edge_pairs(a, EdgePairArray(*coordinates.T))
    checked(monkeypatch)
    assert a.if_any(marker).count() == 1
    assert a.if_none(marker).count() == 2
    assert a.if_all(a.with_area(1.5, None), marker).count() == 1


def test_texts_exact_glob_negation_and_placed_boxes(tmp_path, monkeypatch):
    body = g.text(7, 0, 0, 0, "SIG_A") + g.text(7, 0, 1000, 0, "SIG_B")
    cells = g.structure("LEAF", body)
    cells += g.structure("INNER", g.sref("LEAF", 0, 0, angle=90))
    cells += g.structure("TOP", g.aref("INNER", 10000, 0, 2, 2, 10000, 10000))
    path = tmp_path / "texts.gds"
    path.write_bytes(g.library(cells))
    t = davinci.Layout(str(path)).read_labels(7, 0)
    checked(monkeypatch)
    from davinci import as_boxes, text
    hit = t.texts(text("SIG_A"))
    assert hit.size == 1
    assert hit.count() == 4
    assert t.texts("SIG_?").size == 2
    assert t.texts_not("SIG_A").size == 1
    assert t.texts_not().size == 0
    boxes = t.texts("SIG_A", as_boxes)
    assert boxes.size == 4
    assert _kernel.port_p3_total(CppLayer.adopt(boxes)._p3_region(False), "area") == 16


def test_native_glob_is_case_sensitive_and_escape_is_literal():
    texts = ["A1", "A2", "a1", "A*", "A\\1"]
    assert _kernel.port_p3_matching(texts, "A[!2]").tolist() == [0, 3]
    assert _kernel.port_p3_matching(texts, "A\\1", False).tolist() == [4]
    with pytest.raises(ValueError):
        _kernel.port_p3_matching(texts, "{A1,A2}")


def pairs(host):
    coords = np.array([[0, 0, 1000, 0, 0, 100, 1000, 100],
                       [0, 0, 1000, 0, 0, 0, 0, 2000],
                       [0, 0, 1000, 0, 0, 0, 1000, 1000],
                       [0, 0, 0, 0, 0, 0, 1000, 0]], dtype=np.int32)
    array = EdgePairArray(*coords.T)
    return Layer.from_edge_pairs(host, array)


@pytest.mark.parametrize("name,args,kwargs", [
    ("with_length", (1.,), {}), ("without_length", (1.,), {}),
    ("with_length", (1., "both"), {}), ("without_length", (1.,), {"both": True}),
    ("with_internal_angle", (0,), {}), ("with_internal_angle", (45, 91), {}),
    ("without_internal_angle", (0, 90), {}), ("with_internal_angle", (-100,), {}),
])
def test_pair_filters_are_native_and_match_preserved_rows(request, tmp_path, monkeypatch, name, args, kwargs):
    a = davinci.Layout(fixture(tmp_path, False)).read_layer(1, 0)
    p = pairs(a)
    assert p.count() == p.hier_count() == 4
    assert p.multiplicity_totals() == (4, None)
    checked(monkeypatch)
    assert _matches(request, getattr(p, name)(*args, **kwargs).index_ref.tolist())


def test_select_edges_maps_a_selection_to_its_owner(tmp_path, monkeypatch):
    a = davinci.Layout(fixture(tmp_path, False)).read_layer(1, 0)
    a = a.select([1, 2])
    checked(monkeypatch)
    answer = a.select_edges([0, 1])
    assert answer.lay_type == "edge_ref"
    assert answer.size == 2


@pytest.mark.parametrize("mag", [1, 1.5, 2, 3])
def test_multiplicity_totals_use_rounded_integer_images(tmp_path, monkeypatch, mag):
    import klayout.db as db

    leaf = g.structure("LEAF", g.boundary(1, 0, [(0, 0), (0, 3), (3, 0)]))
    leaf += g.structure("TOP", g.sref("LEAF", 100, 0, mag=mag) + g.sref("LEAF", 200, 0, mag=mag))
    path = tmp_path / "weighted.gds"
    path.write_bytes(g.library(leaf))
    layout = db.Layout()
    layout.read(str(path))
    store = db.DeepShapeStore()
    polygons = list(db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)), store).each())
    area2 = 0
    for polygon in polygons:
        points = list(polygon.each_point_hull())
        area2 += abs(sum(a.x * b.y - b.x * a.y for a, b in zip(points, points[1:] + points[:1])))
    expected = len(polygons), area2
    a = davinci.Layout(str(path)).read_layer(1, 0)
    checked(monkeypatch)
    assert a.multiplicity_totals() == expected


def test_hierarchical_filters_with_the_default_route_decision(tmp_path, monkeypatch):
    settings.flat_ratio_force_flattening = .9
    a = davinci.Layout(fixture(tmp_path, True)).read_layer(1, 0)
    checked(monkeypatch)
    assert a.with_area(1, None).count() == 16
    assert a.rectangles().count() == 16
    assert a.count() == 24
    assert a.hier_count() == 3


def test_raw_selection_restores_merged_semantics_and_keeps_payloads(tmp_path, monkeypatch):
    a = davinci.Layout(fixture(tmp_path, False)).read_layer(1, 0).raw()
    a._net = np.array([1, 2, 3], dtype=np.int64)
    a._net_frame = object()
    checked(monkeypatch)
    selected = a.select([0, 2])
    assert not selected.is_raw()
    assert selected._net.tolist() == [1, 3]
    assert selected._net_frame is a._net_frame


@pytest.mark.parametrize("raw", [False, True])
def test_grid_filter_uses_cpp_for_raw_and_merged_rows(tmp_path, monkeypatch, raw):
    a = davinci.Layout(fixture(tmp_path, False)).read_layer(1, 0)
    a = a.raw() if raw else a
    checked(monkeypatch)
    from davinci._command_bodies.checks import DistanceChecksMixin
    monkeypatch.setattr(DistanceChecksMixin, "ongrid", refused)
    assert a.ongrid(.5).size == 0


def test_strange_polygon_kernel_runs_before_merge(tmp_path, monkeypatch):
    path = tmp_path / "strange.gds"
    path.write_bytes(g.library(g.structure("TOP", g.boundary(1, 0, [(0, 0), (10, 10), (0, 10), (10, 0)]))))
    a = davinci.Layout(str(path)).read_layer(1, 0)
    checked(monkeypatch)
    _kernel.strange_polygon_stats(True)
    result = a.strange_polygon_check()
    stats = _kernel.strange_polygon_stats()
    assert stats["flagged"] == 1
    assert result.size > 0


def test_local_bindings_shadow_scalar_parameters(tmp_path, monkeypatch):
    a = davinci.Layout(fixture(tmp_path, False)).read_layer(1, 0)
    checked(monkeypatch)
    assert a.selected_if("var threshold = 2; threshold == 2", {"threshold": 99}).size == 3


def test_an_unknown_name_is_refused_even_for_zero_rows(tmp_path, monkeypatch):
    a = davinci.Layout(fixture(tmp_path, False)).read_layer(1, 0).select([])
    checked(monkeypatch)
    from davinci.expressions import ExpressionError
    with pytest.raises(ExpressionError, match="not a variable"):
        a.selected_if("unknown")


def test_filters_join_and_align_numeric_and_string_properties(request, tmp_path, monkeypatch):
    rings = [[(0, 0), (0, 1000), (1000, 1000), (1000, 0)],
             [(500, 0), (500, 1000), (1500, 1000), (1500, 0)],
             [(5000, 0), (5000, 1000), (6000, 1000), (6000, 0)]]
    path = tmp_path / "props.gds"
    path.write_bytes(g.library(g.structure("TOP", b"".join(g.boundary(1, 0, r) for r in rings))))
    from davinci.props import Props
    a = davinci.Layout(str(path)).read_layer(1, 0)
    a._props = Props(a.size)
    a._props.put("A", np.array([1., 3., 2.]))
    a._props.put("S", np.array(["a", "z", "b"], dtype=object))
    checked(monkeypatch)
    result = a.with_area(0, None)
    assert _matches(request, sorted(zip(result.props["A"], result.props["S"])))


@pytest.mark.parametrize("pattern", ["?", "A?", "A[!2]", "A[^2]", "A[[]", "A[]2]", "[z-a]", "*a*b*", "A*B", "A\\\\?", "A[.a]", "[!z-a]"])
def test_native_globs_match_scalar_language_for_unicode_and_classes(pattern):
    import fnmatch
    strings = ["", "é", "Aé", "A1", "A2", "A^", "A[", "A]", "A.", "A\\\\1", "A\\nB", "aabbbb", "ab", "a"]
    expected = [i for i, value in enumerate(strings) if fnmatch.fnmatchcase(value, pattern)]
    assert _kernel.port_p3_matching(strings, pattern).tolist() == expected


@pytest.mark.parametrize("raw", [False, True])
def test_hierarchical_filters_preserve_placed_properties(tmp_path, monkeypatch, raw):
    a = davinci.Layout(fixture(tmp_path, True)).read_layer(1, 0)
    a = a.raw() if raw else a
    from davinci.props import Props
    a._props = Props(a.size)
    a._props.put("A", np.array([1., 2., 3.]))
    checked(monkeypatch)
    selected = a.with_area(1, None)
    assert selected.count() == 16
    assert sorted(selected.props["A"]) == [1.]*8 + [2.]*8
