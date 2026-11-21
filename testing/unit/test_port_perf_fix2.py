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
"""Whole-column relations retain exact predicates and avoid quadratic work."""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel, cpproute
from davinci.cpproute import CppLayer
from test_port_p3_filters import refused, rings_of


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """Keep the compiled path active for every regression."""
    monkeypatch.setattr(davinci.settings, "threads", 1)
    monkeypatch.setattr(davinci.settings, "flat_ratio_force_flattening", 0.0)


def _design(tmp_path, deep, width=32):
    """Build contact, containment, protrusion, holes and mirrored array inputs."""
    layout = kdb.Layout()
    leaf = layout.create_cell("LEAF")
    for x in (0, 200, 400, 600, 800):
        leaf.shapes(layout.layer(1, 0)).insert(kdb.Box(x, 0, x + 100, 100))
    hole = kdb.Polygon(kdb.Box(1000, 0, 1200, 200))
    hole.insert_hole(kdb.Box(1040, 40, 1160, 160))
    leaf.shapes(layout.layer(1, 0)).insert(hole)
    for box in ((-10, -10, 110, 110), (220, 20, 240, 40), (260, 60, 280, 80),
                (500, 20, 550, 80), (650, 20, 750, 80), (1080, 80, 1120, 120)):
        leaf.shapes(layout.layer(2, 0)).insert(kdb.Box(*box))
    mid = layout.create_cell("MID")
    mid.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans()))
    upper = layout.create_cell("UPPER")
    upper.insert(kdb.CellInstArray(mid.cell_index(), kdb.Trans()))
    top = layout.create_cell("TOP")
    for turn in range(4):
        top.insert(kdb.CellInstArray(upper.cell_index(), kdb.Trans(turn, bool(turn % 2), turn * 4000, 0)))
    placement = kdb.CellInstArray(
        upper.cell_index(), kdb.Trans(1, True, 20000, 0),
        kdb.Vector(4000, 0), kdb.Vector(0, 4000), 2, 2)
    top.insert(placement)
    if not deep:
        top.flatten(True)
    if width == 64:
        top.shapes(layout.layer(99, 0)).insert(kdb.Box(1 << 30, 0, (1 << 30) + 10, 10))
    path = tmp_path / ("relations.oas" if width == 64 else "relations.gds")
    layout.write(str(path))
    return path, layout, top


def _region(polygons, width):
    """Pass the same rings to the compiled interface at either input width."""
    rings = [[(p.x, p.y) for p in polygon.to_simple_polygon().each_point()]
             for polygon in polygons]
    return _kernel.Region.from_rings(
        1, np.array([p[0] for r in rings for p in r], dtype=f"int{width}"),
        np.array([p[1] for r in rings for p in r], dtype=f"int{width}"),
        np.array([len(r) for r in rings], dtype=np.int64), merge=False)


def _key(polygon):
    """Compare physical geometry without cyclic start or hole-cut artifacts."""
    return str(kdb.Region(polygon).merged())


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("mode", ["inside", "outside", "overlapping", "covering", "interacting"])
@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("bounds", [(1, 2**63 - 1), (1, 1), (2, 2), (3, 4)])
def test_relation_columns_equal_both_oracles(tmp_path, deep, width, mode, negate, bounds):
    """All forms and windows agree with preserved bodies and the database."""
    _path, layout, top = _design(tmp_path, deep, width)
    a = list(kdb.Region(top.begin_shapes_rec(layout.layer(1, 0))).each())
    b = list(kdb.Region(top.begin_shapes_rec(layout.layer(2, 0))).each())
    primary, secondary = _region(a, width), _region(b, width)
    actual = _kernel.port_p3_relation(primary, secondary, mode, *bounds, negate)
    expected = _kernel.port_p3_relation(primary, secondary, mode, *bounds, negate, _reference=True)
    np.testing.assert_array_equal(actual, expected)
    other = kdb.Region()
    for polygon in b:
        other.insert(polygon)
    other.merged_semantics = False
    wanted = []
    for row, polygon in enumerate(a):
        one = kdb.Region(polygon)
        args = (other,) if mode in ("inside", "outside") else (other, *bounds)
        selected = not getattr(one, mode)(*args).is_empty()
        if selected != negate:
            wanted.append(row)
    assert sorted(_key(a[int(r)]) for r in actual) == sorted(_key(a[r]) for r in wanted)


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("mode", ["interacting", "covering"])
@pytest.mark.parametrize("negate", [False, True])
@pytest.mark.parametrize("bounds", [(1, 1), (2, 2), (1, 2**63 - 1)])
def test_independent_partners_exclude_identity_before_dedup(width, mode, negate, bounds):
    """Identical partners survive when an earlier duplicate is the excluded row."""
    a = [kdb.Polygon(kdb.Box(0, 0, 100, 100)), kdb.Polygon(kdb.Box(200, 0, 300, 100))]
    b = [a[0], a[0], kdb.Polygon(kdb.Box(20, 20, 40, 40)), a[1], a[1]]
    primary, secondary = _region(a, width), _region(b, width)
    options = dict(subject_ids=[7, 9], argument_ids=[7, 8, 10, 9, 11], independent_argument=True)
    actual = _kernel.port_p3_relation(primary, secondary, mode, *bounds, negate, **options)
    expected = _kernel.port_p3_relation(primary, secondary, mode, *bounds, negate, _reference=True, **options)
    np.testing.assert_array_equal(actual, expected)
    wanted = [0] if bounds == (2, 2) else [1] if bounds == (1, 1) else [0, 1]
    assert actual.tolist() == ([r for r in (0, 1) if r not in wanted] if negate else wanted)
    oracle = []
    for r, polygon in enumerate(a):
        other, seen = kdb.Region(), set()
        for j, partner in enumerate(b):
            if options["subject_ids"][r] == options["argument_ids"][j] or _key(partner) in seen:
                continue
            seen.add(_key(partner))
            other.insert(partner)
        other.merged_semantics = False
        if (not getattr(kdb.Region(polygon), mode)(other, *bounds).is_empty()) != negate:
            oracle.append(r)
    assert actual.tolist() == oracle


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("negate", [False, True])
def test_covering_identity_column_without_independent_argument(width, negate):
    """Identity exclusion retains the original whole-argument covering predicate."""
    a = [kdb.Polygon(kdb.Box(0, 0, 100, 100)), kdb.Polygon(kdb.Box(200, 0, 300, 100))]
    b = [a[0], kdb.Polygon(kdb.Box(220, 20, 240, 40))]
    options = dict(subject_ids=[1, 2], argument_ids=[1, 3])
    primary, secondary = _region(a, width), _region(b, width)
    actual = _kernel.port_p3_relation(primary, secondary, "covering", 1, 1, negate, **options)
    expected = _kernel.port_p3_relation(primary, secondary, "covering", 1, 1, negate, _reference=True, **options)
    np.testing.assert_array_equal(actual, expected)
    assert actual.tolist() == ([0] if negate else [1])


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("mode", ["inside", "outside", "interacting", "covering", "overlapping"])
@pytest.mark.parametrize("negate", [False, True])
def test_public_raw_relation_stays_native(request, tmp_path, monkeypatch, deep, width, mode, negate):
    """Placed raw columns use the compiled relation and never enter old bodies.

    The old body's rings (the relation on the flattened raw layers, release
    1.2.0's Python bodies) are frozen in ``data/frozen/test_port_perf_fix2.json``.
    """
    from _frozen import Frozen

    path, _layout, _top = _design(tmp_path, deep, width)
    opened = davinci.Layout(str(path))
    if width == 64:
        opened.read_layer(99, 0)
    a, b = opened.read_layer(1, 0).raw(), opened.read_layer(2, 0).raw()
    assert a.coord_dtype == np.dtype(f"int{width}")
    name = ("not_" if negate else "") + mode
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    monkeypatch.setattr(CppLayer, "_cpp_interface", refused)
    before = cpproute.route_counts()["cpp"].get(name, 0)
    got, want = Frozen(__file__).expect(request, rings_of(getattr(a, name)(b)))
    assert got == want
    assert cpproute.route_counts()["cpp"].get(name, 0) == before + 1


@pytest.mark.parametrize("mode", ["inside", "outside", "overlapping", "covering", "interacting"])
@pytest.mark.parametrize("dense", [False, True])
def test_relation_candidate_work_scales_with_column(mode, dense):
    """Ten times the rows cannot cause a hundred times the measured native work."""
    work = []
    dense_queries = 0
    for n in (1000, 10000):
        height = 100000 if dense else 10
        # Keep each polygon's geometry fixed as the row count grows, and
        # permute long boxes so index quality cannot rely on row order.
        order = np.random.default_rng(13).permutation(n)
        a = [kdb.Polygon(kdb.Box(int(i) * 20, 0, int(i) * 20 + 10, height)) for i in order]
        b = [kdb.Polygon(kdb.Box(int(i) * 20 + 2, 2, int(i) * 20 + 8, 8)) for i in order]
        primary, secondary = _region(a, 64), _region(b, 64)
        before, old_dense = _kernel.port_p3_relation_work()
        # Index the tall boxes for ordinary interactions and for other forms.
        args = (primary, secondary) if mode == "interacting" else (secondary, primary)
        selected = _kernel.port_p3_relation(*args, mode)
        assert len(selected) == (0 if mode in ("outside", "covering") else n)
        after, new_dense = _kernel.port_p3_relation_work()
        work.append(after - before)
        dense_queries += new_dense - old_dense
    assert 0 < work[0] and work[1] < 35 * work[0], work
    if dense:
        assert dense_queries > 0


@pytest.mark.parametrize("width", [32, 64])
def test_dense_contacts_keep_holes_slopes_and_boundary_touches(width):
    """The dense tree changes candidates only, including hole-boundary contacts."""
    source = []
    for i in range(1000):
        polygon = kdb.Polygon(kdb.Box(i * 40, 0, i * 40 + 20, 100000))
        polygon.insert_hole(kdb.Box(i * 40 + 4, 40000, i * 40 + 16, 60000))
        source.append(polygon)
    source.append(kdb.Polygon([kdb.Point(50000, 0), kdb.Point(60000, 100000),
                               kdb.Point(60020, 100000), kdb.Point(50020, 0)]))
    argument = [kdb.Polygon(kdb.Box(5, 45000, 15, 55000)),
                kdb.Polygon(kdb.Box(44, 45000, 48, 55000)),
                kdb.Polygon(kdb.Box(82, 2, 88, 8)),
                kdb.Polygon(kdb.Box(55000, 50000, 55020, 50020))]
    other = kdb.Region()
    for polygon in argument:
        other.insert(polygon)
    expected = [r for r, polygon in enumerate(source)
                if not kdb.Region(polygon).interacting(other).is_empty()]
    before = _kernel.port_p3_relation_work()[1]
    actual = _kernel.port_p3_relation(_region(source, width), _region(argument, width), "interacting")
    assert actual.tolist() == expected
    assert _kernel.port_p3_relation_work()[1] > before


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("mode", ["inside", "outside", "overlapping", "covering", "interacting"])
@pytest.mark.parametrize("negate", [False, True])
def test_short_raw_rows_retain_the_original_row_numbers(width, flip, mode, negate):
    """Empty and short carrier rows cannot shift a later real polygon's ID."""
    short = _kernel.Region.from_rings(
        0, np.array([1, 2, 3, 0, 0, 10, 10], dtype=f"int{width}"),
        np.array([1, 2, 3, 0, 10, 10, 0], dtype=f"int{width}"),
        np.array([1, 2, 0, 4], dtype=np.int64), merge=False)
    proper = _region([kdb.Polygon(kdb.Box(-1, -1, 11, 11))], width)
    primary, secondary = (proper, short) if flip else (short, proper)
    # These are the preserved carrier semantics, including zero-area rows.
    positive = ({"inside": [], "outside": [], "overlapping": [0], "covering": [0], "interacting": [0]} if flip else
                {"inside": [0, 1, 3], "outside": [], "overlapping": [3], "covering": [], "interacting": [3]})[mode]
    expected = [r for r in range(1 if flip else 4) if r not in positive] if negate else positive
    options = dict(independent_argument=mode == "interacting")
    actual = _kernel.port_p3_relation(primary, secondary, mode, negate=negate, **options)
    reference = _kernel.port_p3_relation(primary, secondary, mode, negate=negate, _reference=True, **options)
    assert actual.tolist() == expected
    np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("exclude_polygon", [False, True])
def test_covering_identity_keeps_slots_for_short_argument_rows(width, exclude_polygon):
    """Identity columns name bridge rows, including preceding empty rings."""
    short = _kernel.Region.from_rings(
        0, np.array([1, 2, 3, 0, 0, 10, 10], dtype=f"int{width}"),
        np.array([1, 2, 3, 0, 10, 10, 0], dtype=f"int{width}"),
        np.array([1, 2, 0, 4], dtype=np.int64), merge=False)
    proper = _region([kdb.Polygon(kdb.Box(-1, -1, 11, 11))], width)
    ids = [0, 1, 2, 9] if exclude_polygon else [9, 1, 2, 3]
    actual = _kernel.port_p3_relation(
        proper, short, "covering", 1, 1, subject_ids=[9], argument_ids=ids)
    assert actual.tolist() == ([] if exclude_polygon else [0])
