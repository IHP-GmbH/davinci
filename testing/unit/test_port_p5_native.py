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
"""Small connectivity ports, with independent arithmetic and graph oracles."""

from fractions import Fraction
import os
import subprocess
import sys

import numpy as np
import pytest

import davinci
from davinci import _kernel as core
from davinci.settings import settings


def _oracle_components(n, a, b, active=False):
    parent = list(range(n))

    def find(i):
        while i != parent[i]:
            i = parent[i]
        return i

    present = set(a) | set(b)
    for x, y in zip(a, b):
        x, y = find(x), find(y)
        parent[max(x, y)] = min(x, y)
    roots = [find(i) for i in range(n)]
    occupied = {roots[i] for i in range(n) if not active or i in present}
    rank = {r: k for k, r in enumerate(sorted(occupied))}
    return [rank[roots[i]] if not active or i in present else -1 for i in range(n)]


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("active", [False, True])
def test_native_components_match_an_independent_partition(seed, active):
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, 47, size=(2, 83), dtype=np.int64)
    # More than 256 duplicate edges must never erase a connection.
    a, b = np.r_[a, np.full(300, 0)], np.r_[b, np.full(300, 46)]
    labels, count = core.port_p5_components(a, b, 51, active_only=active, threads=1)
    expected = _oracle_components(51, a.tolist(), b.tolist(), active)
    assert labels.tolist() == expected
    assert count == len(set(expected) - {-1})


def test_native_component_boundaries_and_offset():
    assert core.port_p5_components([], [], 0)[1] == 0
    assert core.port_p5_components([], [], 3)[0].tolist() == [0, 1, 2]
    got = core.port_p5_components([0, 1], [0, 0], 5, offset_b=3, active_only=True)
    assert got[0].tolist() == [0, 0, -1, 0, -1]
    for a, b, n in (([-1], [0], 2), ([0], [2], 2), ([0], [], 2)):
        with pytest.raises(ValueError):
            core.port_p5_components(a, b, n)
    with pytest.raises(ValueError):
        core.port_p5_components([], [], -1)


def test_incremental_components_keep_first_ring_numbering():
    old = np.array([0, 1, 0, 2], dtype=np.int64)
    # Subgraph layer 0 has two rows, new layer 2 has two rows.
    got, remap, count = core.port_p5_extend_components(
        old, [0, 2, 4], 3, [0, 0, 0, 1], [0, 2], [0, 2], [2])
    assert count == 3
    assert got.tolist() == [0, 0, 0, 1, 0, 2]
    assert remap.tolist() == [0, 0, 1]


def test_rows_with_disagreeing_copies_are_torn():
    labels, torn = core.port_p5_rows_and_forks([3, 4, 3, 3], [0, 0, 1, 2], 4)
    assert labels.tolist() == [4, 3, 3, 0]
    assert torn.tolist() == [True, False, False, False]
    assert core.port_p5_rows_and_forks([], [], 2, True)[1].tolist() == [True, True]


def _stream(polygons):
    return (np.array([x for poly in polygons for x, _y in poly], dtype=np.int64),
            np.array([y for poly in polygons for _x, y in poly], dtype=np.int64),
            np.array([len(poly) for poly in polygons], dtype=np.int64))


def _box(x, y, w=10, h=10):
    return [(x, y), (x, y+h), (x+w, y+h), (x+w, y)]


def test_ring_areas_are_exact_at_integer_extremes_and_keep_empty_rows():
    lo, hi = -(2**31), 2**31-1
    stream = _stream([_box(lo, lo, 2, 3), [], [(hi-3, hi-3), (hi, hi-3), (hi-3, hi)]])
    assert core.port_p5_ring_areas(*stream).tolist() == [6, 0, 4]
    picked = core.port_p5_take_rings(*stream, [2, 0, 1])
    assert picked[2].tolist() == [3, 4, 0]
    assert core.port_p5_ring_areas(*picked).tolist() == [4, 6, 0]
    with pytest.raises(ValueError):
        core.port_p5_ring_areas([0], [0], [2])


def test_component_geometry_merges_overlaps_and_keeps_distinct_nets():
    stream = _stream([_box(0, 0), _box(5, 0), _box(0, 0)])
    rings, net, area, boundary = core.port_p5_net_geometry(*stream, [0, 0, 1], 3)
    assert area.tolist() == [150, 100, 0]
    assert boundary.tolist() == [50, 40, 0]
    assert net.tolist() == [0, 1]
    assert core.port_p5_ring_areas(*rings).tolist() == [150, 100]


# Exact-rational spelling of KLayout's ``db::epsilon`` (dbTypes.h:38): a
# diode factor below it is absent.
_EPSILON_FRACTION = Fraction(1, 10**10)
# The literal ``1e-6`` effective-area cutoff (dbLayoutToNetlist.cc:2037-2041).
_EFFECTIVE_EPSILON = Fraction(1, 10**6)


def _oracle_effective(area, perimeter, area_factor, perimeter_factor, dbu):
    """Each net's effective area as a python-integer fraction.

    Parameters
    ----------
    area, perimeter : numpy.ndarray
        int64 per net, in dbu^2 and dbu.
    area_factor, perimeter_factor : Fraction
        The spec's factors (each under the 1e-6 cutoff counts as 0).
    dbu : int
        Database units per micron.

    Returns
    -------
    tuple
        ``(numerator, denominator)``: object (python int) per net, and one int.
    """
    af = area_factor if abs(area_factor) > _EFFECTIVE_EPSILON else Fraction(0)
    pf = perimeter_factor if abs(perimeter_factor) > _EFFECTIVE_EPSILON else Fraction(0)
    a, b = af.numerator, af.denominator
    p, q = pf.numerator, pf.denominator
    num = area.astype(object) * (a * q) + perimeter.astype(object) * (p * b * dbu)
    return num, b * q


def _oracle_antenna_verdict(ratio, gate, metal, diodes, dbu):
    """The antenna verdict per net, decided exactly in python integers.

    The 1.2.0 engine's host reference form, kept here as the oracle.

    Parameters
    ----------
    ratio : Fraction
        The allowed ratio.
    gate, metal : tuple
        ``(area, perimeter, area_factor, perimeter_factor)``: int64 numpy per
        net, and the spec's two Fractions.
    diodes : list of tuple
        ``(area, factor)`` per diode spec.
    dbu : int
        Database units per micron.

    Returns
    -------
    numpy.ndarray
        bool per net.
    """
    g_n, g_d = _oracle_effective(*gate, dbu)
    m_n, m_d = _oracle_effective(*metal, dbu)
    live = np.asarray(g_n > g_d, dtype=bool)
    denominators = 1
    for _area, factor in diodes:                      # loop-ok: args
        if abs(factor) >= _EPSILON_FRACTION:
            denominators *= factor.denominator
    common = ratio.denominator * denominators
    r_n = np.full(g_n.shape[0], ratio.numerator * dbu * dbu * denominators, dtype=object)
    skip = np.zeros(g_n.shape[0], dtype=bool)
    for area, factor in diodes:                       # loop-ok: args
        if abs(factor) < _EPSILON_FRACTION:
            skip |= np.asarray(area) > 0
            continue
        coefficient = factor.numerator * ratio.denominator * (denominators // factor.denominator)
        r_n = r_n + np.asarray(area).astype(object) * coefficient
    lhs = m_n * (g_d * common * dbu * dbu)
    rhs = r_n * g_n * m_d
    return live & ~skip & np.asarray(lhs > rhs, dtype=bool)


@pytest.mark.parametrize("seed", range(6))
def test_exact_antenna_arithmetic_matches_fraction_oracle(seed):
    oracle = _oracle_antenna_verdict

    rng = np.random.default_rng(seed)
    ga, gp, ma, mp, da = rng.integers(0, 10000, size=(5, 25), dtype=np.int64)
    ga[0], ma[0], da[0] = 0, 10000, 0
    gate = ga, gp, Fraction(3, 7), Fraction(1, 3)
    metal = ma, mp, Fraction(2, 5), Fraction(7, 11)
    diodes = [(da, Fraction(5, 9))]
    ratio = Fraction(2**180+1, 2**180)
    expected = oracle(ratio, gate, metal, diodes, 1000)
    got = core.port_p5_antenna_verdict(ratio, gate, metal, diodes, 1000)
    np.testing.assert_array_equal(got, expected)


def test_antenna_ties_cutoffs_and_bare_diodes():
    z = np.zeros(4, dtype=np.int64)
    a = np.array([1, 2, 2, 2], dtype=np.int64)
    m = np.array([100, 4, 5, 100], dtype=np.int64)
    diode = np.array([0, 0, 0, 1], dtype=np.int64)
    got = core.port_p5_antenna_verdict(
        Fraction(2), (a, z, Fraction(1), Fraction(0)),
        (m, z, Fraction(1), Fraction(0)), [(diode, Fraction(0))], 1)
    assert got.tolist() == [False, False, True, False]


def test_compiled_expression_has_ieee_division_and_string_properties():
    from davinci.expressions import compile_expression

    program = compile_expression("var r = area(m)/area; put('r', r); put('tag', 'wire'); skip(r < 2)")
    values, skipped = core.port_p5_evaluate_nets(
        program.tree, [0, 1, 2], [2, 0, 2], [6, 0, 6],
        {"m": ([8, 3, 2], [12, 8, 6])}, 1)
    assert values["r"].tolist() == [4, float("inf"), 1]
    assert values["tag"].tolist() == ["wire"]*3
    assert skipped.tolist() == [False, False, True]


def test_native_csr_preserves_multiplicity_and_bfs_depth():
    graph = core.PortP5CellGraph([1, 1, 2, 2], [0, 0, 1, 0], 4)
    assert graph.nnz == 3 and graph.shape == (4, 4)
    assert graph.toarray().tolist() == [[0, 0, 0, 0], [2, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]]
    assert (graph != graph).nnz == 0
    assert core.port_p5_graph_depth([1, 1, 2, 2], [0, 0, 1, 0], 4, [0]).tolist() == [0, 1, 1, -1]


def test_array_interfaces_import_neither_tensor_nor_sparse_packages():
    code = """
import builtins
real = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'scipy'):
        raise AssertionError('legacy computation imported: ' + name)
    return real(name, *args, **kwargs)
builtins.__import__ = guarded
import numpy as np
from davinci._port_p5_cmds import single_interaction_group
out = single_interaction_group(np.array([0]), np.array([1]), 3)
assert out['group_of'].tolist() == [0, 0, 1]
"""
    subprocess.run([sys.executable, "-c", code], check=True, env=dict(os.environ, OMP_NUM_THREADS="1"))


@pytest.mark.parametrize("deep", [False, True])
def test_connect_extract_and_antenna_execute_without_preserved_bodies(tmp_path, monkeypatch, deep):
    import _gdsgen as g

    def refused(*_args, **_kwargs):
        raise AssertionError("preserved extraction or antenna body executed")

    body = g.boundary(1, 0, _box(0, 0)) + g.boundary(2, 0, _box(0, 0, 20, 10))
    cells = g.structure("LEAF", body)
    if deep:
        cells += g.structure("MID", g.sref("LEAF", 0, 0))
        cells += g.structure("UP", g.sref("MID", 0, 0))
        refs = b"".join(g.sref("UP", 100*i, 0, reflect=bool(i % 2), angle=90*(i % 4)) for i in range(8))
        refs += g.aref("UP", 1000, 0, 2, 2, 100, 100)
        cells += g.structure("TOP", refs)
    path = tmp_path / "native.gds"
    path.write_bytes(g.library(cells))
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", .99 if deep else 0)
    layout = davinci.Layout(str(path))
    gate, metal = layout.read_layer(1), layout.read_layer(2)
    conn = layout.connectivity()
    conn.connect(gate, metal)
    conn.extract()
    assert isinstance(conn._labels, core.PortP5Columns)
    if deep:
        assert all(isinstance(conn._copies[name], core.PortP5Column)
                   for name in ("comp", "frame", "bounds", "torn", "net_frame"))
    assert conn.nets(gate).net_ids is not None
    from davinci._command_bodies.layer import LayerBodies

    monkeypatch.setattr(LayerBodies, "merged", refused)
    assert conn.nets(gate).merged().net_ids is not None
    hit = conn.antenna_check(gate, metal, 1)
    assert hit.size == (12 if deep else 1)
    evaluated = conn.evaluate_nets(gate, {"m": metal}, "put('r', area(m)/area)")
    np.testing.assert_allclose(evaluated._props.column("r"), 2)
    assert all(isinstance(value, (core.PortP5Columns, core.PortP5Geometry))
               for value in conn._merged.values())


def test_detailed_hierarchy_map_keeps_relative_frames_and_array_offsets():
    hier = {name: [] for name in (
        "s_parent", "s_child", "s_code", "s_x", "s_y", "a_parent", "a_child", "a_code",
        "a_x", "a_y", "a_cols", "a_rows", "a_cx", "a_cy", "a_rx", "a_ry")}
    hier.update(cell_count=2, tops=[1], a_parent=[1], a_child=[0], a_code=[0],
                a_x=[0], a_y=[0], a_cols=[3], a_rows=[1],
                a_cx=[10], a_cy=[0], a_rx=[0], a_ry=[0])
    x, y, sizes = _stream([_box(0, 0), _box(20, 0)])
    pairs, lattice, frames = core.port_p5_interaction_map(
        hier, {"x": x, "y": y, "sizes": sizes, "cell": [0, 0]}, 1)
    assert list(zip(*pairs)) == [(0, 1)]
    assert frames["ptr"].tolist() == [0, 2]
    assert sorted(frames["dx"].tolist()) == [-20, -10]
    assert frames["angle"].tolist() == [0, 0]
    assert any(p == q and array == 0 and dc == 1 and dr == 0 and cell == 1
               for p, q, array, dc, dr, cell in zip(*lattice))


@pytest.mark.parametrize("overlap,area", [(1, 150), (2, 50), (3, 0)])
def test_native_group_merge_selects_coverage_strata(overlap, area):
    x, y, sizes = _stream([_box(0, 0), _box(5, 0)])
    got = core.port_p5_merge_groups(x, y, sizes, [0, 1], [0, 0], [0], [0], overlap=overlap)
    assert int(core.port_p5_ring_areas(got["x"], got["y"], got["sizes"]).sum()) == area
    empty = core.port_p5_merge_groups(x, y, sizes, [0, 1], [0, 0], [0], [0], selected=[])
    assert len(empty["sizes"]) == 0
    with pytest.raises(IndexError, match="interaction groups"):
        core.port_p5_merge_groups(x, y, sizes, [0, 1], [0, 0], [0], [0], selected=[2])


def test_public_hierarchy_maps_and_merge_bypass_reference_walks(tmp_path):
    import _gdsgen as g

    cells = g.structure("L", g.boundary(1, 0, _box(0, 0, 20, 10)))
    cells += g.structure("M", g.sref("L", 0, 0))
    cells += g.structure("TOP", g.aref("M", 0, 0, 3, 1, 10, 0))
    path = tmp_path / "maps.gds"
    path.write_bytes(g.library(cells))
    layout = davinci.Layout(str(path))
    layer = layout.read_layer(1)
    assert layer.find_polygon_interactions().size == 0
    assert layer.lattice_interactions_array.size > 0
    groups = layer.find_interaction_groups()
    assert len(groups["group_ptr"]) == 2
    got = layer.merge_interaction_groups()
    scalar = layer.merge_interaction_groups(select=0)
    assert len(scalar["sizes"]) == len(got["sizes"])
    assert int(core.port_p5_ring_areas(got["x"], got["y"], got["sizes"]).sum()) == 400


@pytest.mark.parametrize("deep", [False, True])
def test_named_and_global_joins_bypass_preserved_bodies(tmp_path, monkeypatch, deep):
    import _gdsgen as g

    geometry = g.boundary(1, 0, _box(0, 0)) + g.boundary(1, 0, _box(30, 0))
    geometry += g.text(2, 0, 5, 5, "VDD") + g.text(2, 0, 35, 5, "VDD")
    path = tmp_path / "names.gds"
    cells = g.structure("LEAF" if deep else "TOP", geometry)
    if deep:
        cells += g.structure("MID", g.sref("LEAF", 0, 0))
        cells += g.structure("UP", g.sref("MID", 0, 0))
        cells += g.structure("TOP", g.aref("UP", 0, 0, 2, 2, 100, 100))
    path.write_bytes(g.library(cells))
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", .99 if deep else 0)
    layout = davinci.Layout(str(path))
    shapes, labels = layout.read_layer(1), layout.read_labels(2)
    for method, arguments in (("connect_implicit", ("*", "V*")),
                              ("connect_explicit", ("*", ["VDD"])),
                              ("connect_global", (shapes, "supply")),
                              ("soft_connect_global", (shapes, "supply"))):
        conn = layout.connectivity()
        conn.soft_connect(shapes, labels)
        getattr(conn, method)(*arguments)
        conn.extract()
        ids = conn.nets(shapes).net_ids
        assert len(ids) == (8 if deep else 2)
        assert len(set(ids.tolist())) == 1
        assert isinstance(conn._texts[1], core.PortP5TextColumn)
        assert conn._texts[1].count("VDD") == (8 if deep else 2)
        assert conn._texts[1].count(0) == 0 and "VDD" in conn._texts[1]
        conn.clear_connections()
        assert conn.cache_rule_pairs(False) is None


@pytest.mark.parametrize("source", [
    "put('v', 1 ? 'yes' : 3)",
    "put('v', 0 ? 'yes' : 3)",
    "put('v', area ? 'yes' : 3)",
    "put('v', area ? 'yes' : '')",
    "var v = area ? 3 : 2; put('v', v*2+1)",
    "put('v', area ? 'yes' : 3); skip(area < 1)",
    "put('v', !(area(m) <= area) || area == 0)",
])
def test_native_expression_columns_match_the_preserved_evaluator(source):
    from davinci.expressions import Context, compile_expression

    program = compile_expression(source)
    area = np.array([1, 0], dtype=np.int64)
    secondary = np.array([2, 3], dtype=np.int64)
    context = Context(2, scalars={"area": area.astype(float), "perimeter": area.astype(float)},
                      keyed={"area": {"m": secondary.astype(float)}, "perimeter": {}})
    program.run(context)
    written, skipped = core.port_p5_evaluate_nets(
        program.tree, [0, 1], area, area, {"m": (secondary, secondary)}, 1)
    assert written.keys() == context.written.keys()
    for name, value in context.written.items():
        np.testing.assert_array_equal(written[name], np.broadcast_to(value, (2,)))
    np.testing.assert_array_equal(skipped, context.skipped)


@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.uint32, np.bool_])
def test_native_column_holds_the_engine_array_without_a_copy(dtype):
    """A retained column is the engine's array itself (1.2.0's records held their arrays): no byte copied (W324),
    the memory shared, the array alive for as long as the handle is; a strided column is copied once, counted."""
    import gc
    import weakref

    core.port_p5_bytes_copied(reset=True)
    source = np.array([0, 1, 1, 0], dtype=dtype)
    held = core.PortP5Column(source)
    view = np.asarray(held)
    assert view.dtype == source.dtype and view.tolist() == source.tolist()
    assert np.shares_memory(view, source) and np.asarray(held) is view
    assert core.port_p5_bytes_copied()["into"] == 0
    weak = weakref.ref(source)
    del source, view
    gc.collect()
    assert weak() is not None
    view = np.asarray(held)
    del held
    gc.collect()
    assert view.tolist() == [0, 1, 1, 0]
    assert np.asarray(core.PortP5Column(np.array([], dtype=dtype))).size == 0
    strided = np.array([0, 9, 1, 9, 1, 9, 0, 9], dtype=dtype)[::2]
    assert np.asarray(core.PortP5Column(strided)).tolist() == [0, 1, 1, 0]
    assert core.port_p5_bytes_copied(reset=True)["into"] == strided.nbytes


def test_native_geometry_pins_its_own_columns_and_constant_columns_are_compact():
    import gc

    stream = _stream([_box(0, 0), _box(5, 0)])
    held = core.port_p5_net_geometry(*stream, [0, 0], 1, own=True)
    assert isinstance(held, core.PortP5Geometry)
    area, boundary, x = held[2], held[3], held[0][0]
    del held
    gc.collect()
    assert area.tolist() == [150] and boundary.tolist() == [50]
    assert len(x) == 4
    repeated = core.PortP5Column(np.broadcast_to(np.int64(7), (17,)))
    assert np.asarray(repeated).strides == (0,)
    assert np.asarray(repeated).tolist() == [7] * 17


def test_named_map_buffers_release_views_and_preserve_float_metadata():
    import gc
    import weakref
    from davinci._port_p5_cmds import BufferTable, PairTable

    table = BufferTable({"angle": np.array([0., 90.]), "ptr": np.array([0, 2]), "none": None})
    view = table["angle"]
    assert view.tolist() == [0., 90.] and table["none"] is None
    weak = weakref.ref(view)
    del view
    gc.collect()
    assert weak() is None
    pairs = PairTable(([0], [1]))
    assert pairs.pid_1.tolist() == [0] and pairs.size == 1


@pytest.mark.parametrize("deep", [False, True])
def test_commands_finish_in_a_fresh_process_without_tensor_or_sparse_imports(tmp_path, deep):
    import _gdsgen as g

    body = g.boundary(1, 0, _box(0, 0)) + g.boundary(2, 0, _box(0, 0, 20, 10))
    body += g.text(3, 0, 5, 5, "VDD")
    cells = g.structure("LEAF" if deep else "TOP", body)
    if deep:
        cells += g.structure("MID", g.sref("LEAF", 0, 0))
        cells += g.structure("UP", g.sref("MID", 0, 0))
        cells += g.structure("TOP", g.sref("UP", 200, 0, angle=90, reflect=True)
                             + g.aref("UP", 500, 0, 2, 2, 100, 100))
    path = tmp_path / "guard.gds"
    path.write_bytes(g.library(cells))
    code = """
import builtins, sys
original = builtins.__import__
def guard(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'scipy'):
        raise AssertionError('legacy package imported: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guard
import davinci
from davinci.settings import settings
settings.flat_ratio_force_flattening = .99
layout = davinci.Layout(sys.argv[1])
a, b, labels = layout.read_layer(1), layout.read_layer(2), layout.read_labels(3)
c = layout.connectivity()
c.connect(a, b)
c.soft_connect(a, labels)
c.connect_implicit('*', 'V*')
c.extract()
assert len(c.nets(a).net_ids) > 0
assert c.antenna_check(a, b, 1).size == int(sys.argv[2])
assert c.evaluate_nets(a, {'m': b}, "put('r', area(m)/area)").size == int(sys.argv[2])
a.find_polygon_interactions()
a.find_interaction_groups()
assert len(a.merge_interaction_groups()['sizes']) > 0
"""
    subprocess.run([sys.executable, "-c", code, str(path), str(5 if deep else 1)], check=True,
                   env=dict(os.environ, OMP_NUM_THREADS="1"))
