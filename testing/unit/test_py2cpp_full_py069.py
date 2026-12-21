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
"""Joins and read columns against the reference bodies (67173255).

The join family stays interface -- routing on layer state, each step one compiled call -- but
four bodies changed since the reference as their columns became native-owned: the read columns
(``_local_read_columns``), the deep join's four column joins (``_deep_join``), the deep owner's
registry ids (``_deep_owner_of_columns``) and the deep edge properties (``_edge_properties``).
Each is compared with its 67173255 body, copied verbatim, on flat and deep reads, references,
empty sides, raw sides and property rows; the public joins answer the same with the reference
bodies in place.
"""
import numpy as np
import pytest

import davinci
from davinci import _kernel, _port_p2_cmds as p2
from davinci.props import Props
from davinci.settings import settings

import _gdsgen as g

pytestmark = pytest.mark.host


def deep_cpp_route(monkeypatch):
    """The CPU run's deep route, small fixtures included (test_wave_c_deep_join's settings)."""
    from davinci import _cppcmds, _cppresolve

    monkeypatch.setattr(settings, "mode", "deep")
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(_cppcmds, "_DEEP_PAIR_FLAT_FLOOR", 0)
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 0)


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    deep_cpp_route(monkeypatch)


def base_local_read_columns(source):
    """``_local_read_columns`` at 67173255, verbatim."""
    from davinci.cpproute import _host

    base = source._refbase()
    if base is None:
        if not source._is_read():
            return None
        x, y, starts, sizes = source._x, source._y, source._offsets, source._sizes
        owners = source.polygon_array.cell_trans_id
    else:
        if not base.is_original:
            return None
        x, y, starts, sizes = base.x, base.y, base.offsets, base.sizes
        owners = base.polygon_array.cell_trans_id
    x, y, starts, sizes, owners = (_host(c) for c in (x, y, starts, sizes, owners))  # loop-ok: five buffers
    if base is None:
        return x, y, starts[:-1], sizes, owners
    rows = _host(source._index_ref)
    return (x, y, *(_kernel.port_p2_compose_rows(c, rows)
                    for c in (starts, sizes, owners)))  # loop-ok: three buffers


def base_deep_join(left, right):
    """``_deep_join`` at 67173255, verbatim (its owner built by the reference owner body)."""
    from davinci._cppcmds import _deep_pair_wanted
    from davinci._native_builders import host_attributed_rows
    from davinci._runcontext import device_word
    from davinci.cpproute import CppLayer
    from davinci.placement import can_flatten_natively, host_plan

    if not _deep_pair_wanted(left, right, empty_ok=True):
        return None
    mine, theirs = (side if getattr(side, "_source", None) is None else side._source
                    for side in (left, right))  # loop-ok: two
    core = mine._layout
    if device_word() != "cpu" or core is None or theirs._layout is not core or not can_flatten_natively(core):
        return None
    plan = host_plan(core)
    a, b = host_attributed_rows(mine, plan), host_attributed_rows(theirs, plan)
    if a is None or b is None or a[0].dtype != b[0].dtype:
        return None
    out = base_deep_owner_of_columns(mine, *(_kernel.port_p2_join_column(p, q) for p, q in zip(a, b)))  # loop-ok: four
    out._raw = left._raw
    return CppLayer.adopt(out)


def base_deep_owner_of_columns(like, x, y, sizes, variants):
    """``_deep_owner_of_columns`` at 67173255, verbatim."""
    from davinci.arrays.polygon import PolygonArray
    from davinci.layer import Layer

    counts = np.asarray(sizes).astype(np.uint32, copy=False)
    made = Layer.from_vertices(like.layer, like.datatype, np.asarray(x), np.asarray(y), np.asarray(sizes),
                               polygon_array=PolygonArray(np.asarray(variants).astype(np.uint32, copy=False), counts),
                               layout=like._layout)
    made._deep_rows = True
    made._in_cells = False
    try:
        kept = object.__getattribute__(like, "_plan")
    except AttributeError:
        kept = None
    if kept is not None and kept.get("n_ct") == made._nct():
        from davinci.layer import keep_plan

        keep_plan(made, kept)
    made._register(like._layout.store, is_original=False)
    return made


def base_edge_properties(layer):
    """``_edge_properties`` at 67173255, verbatim."""
    if layer._props is not None and layer._source is not None and layer._rings is not None:
        return layer._props.select(layer._rings)
    return layer._props


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


BODY = (g.boundary(1, 0, _rect(0, 0, 1000, 800)) + g.boundary(1, 0, _rect(700, 0, 1700, 800))
        + g.boundary(1, 0, [(2000, 0), (2600, 0), (2000, 600)])
        + g.boundary(2, 0, _rect(200, -100, 1200, 1000)) + g.boundary(2, 0, _rect(4000, 0, 5000, 1000)))


def layout_of(tmp_path, deep):
    if deep:
        cells = g.structure("LEAF", BODY) + g.structure(
            "TOP", g.aref("LEAF", 0, 0, 4, 4, 10000, 10000) + g.sref("LEAF", 100000, 0, angle=90)
            + g.sref("LEAF", 0, 100000, reflect=True))
    else:
        cells = g.structure("TOP", BODY)
    path = tmp_path / ("deep.gds" if deep else "flat.gds")
    path.write_bytes(g.library(cells))
    return davinci.Layout(str(path))


def listed(value):
    if value is None:
        return None
    array = np.asarray(value.export() if hasattr(value, "export") else value)
    return str(array.dtype), array.tolist()


def outcome(call):
    try:
        return call()
    except Exception as error:  # noqa: BLE001 -- the error itself is the observation
        return type(error), str(error)


def sources(tmp_path, deep):
    """Read owners, a reference into each, and a generated owner (not a read)."""
    from davinci.cpproute import CppLayer

    layout = layout_of(tmp_path, deep)
    a, b = CppLayer.adopt(layout.read_layer(1, 0)), CppLayer.adopt(layout.read_layer(2, 0))
    picked = a.interacting(b)
    return {"read": a._source, "other read": b._source, "reference": CppLayer.adopt(picked)._source,
            "generated": CppLayer.adopt(a.sized(0.01))._source}


@pytest.mark.parametrize("deep", [False, True])
def test_read_columns_match_the_reference(tmp_path, deep):
    for name, source in sources(tmp_path, deep).items():  # loop-ok: four sources
        want = outcome(lambda: base_local_read_columns(source))
        got = outcome(lambda: p2._local_read_columns(source))
        want = want if want is None or isinstance(want[0], type) else tuple(listed(c) for c in want)
        got = got if got is None or isinstance(got[0], type) else tuple(listed(c) for c in got)
        assert got == want, name


def joined(out):
    from davinci._cppcmds import _flat_rows

    if out is None:
        return None
    pa = out.polygon_array if out.lay_type == "polygon" else None
    owner = out._source if getattr(out, "_source", None) is not None else out
    flags = tuple(getattr(owner, k, None) for k in ("_deep_rows", "_in_cells", "_raw"))
    columns = tuple(listed(c) for c in _flat_rows(out)[:3])
    return out.lay_type, out.size, columns, flags, None if pa is None else (listed(pa.cell_trans_id),)


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("sides", ["both", "empty right", "empty left", "self"])
def test_the_deep_join_matches_the_reference(tmp_path, deep, sides):
    from davinci.cpproute import CppLayer

    def operands():
        layout = layout_of(tmp_path, deep)
        a, b, empty = (CppLayer.adopt(layout.read_layer(n, 0)) for n in (1, 2, 3))
        return {"both": (a, b), "empty right": (a, empty), "empty left": (empty, a), "self": (a, a)}[sides]

    want = outcome(lambda: joined(base_deep_join(*operands())))
    got = outcome(lambda: joined(p2._deep_join(*operands())))
    assert got == want
    if deep and sides == "both":
        assert want is not None, "the fixture stopped taking the deep join"


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("variant", ["merged", "raw left", "raw right", "props"])
def test_the_public_join_answers_as_with_the_reference_bodies(tmp_path, monkeypatch, deep, variant):
    def run():
        layout = layout_of(tmp_path, deep)
        a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
        if variant == "raw left":
            a = a.raw()
        elif variant == "raw right":
            b = b.raw()
        elif variant == "props":
            a._props = Props(a.size)
            a._props.put("id", np.arange(a.size, dtype=np.float64))
        out = a.join(b)
        props = None if out._props is None else {k: [repr(v) for v in col] for k, col in out._props.as_dict().items()}
        return joined(out), props

    for name, body in (("_deep_join", base_deep_join), ("_deep_owner_of_columns", base_deep_owner_of_columns),
                       ("_local_read_columns", base_local_read_columns)):  # loop-ok: three bodies
        monkeypatch.setattr(p2, name, body)
    want = outcome(run)
    monkeypatch.undo()
    deep_cpp_route(monkeypatch)
    assert outcome(run) == want
    assert not isinstance(want[0], type)


@pytest.mark.parametrize("deep", [False, True])
def test_edge_properties_match_the_reference(tmp_path, deep):
    from davinci.cpproute import CppLayer

    layout = layout_of(tmp_path, deep)
    edges = CppLayer.adopt(layout.read_layer(1, 0).to_edges())
    edges._props = Props(edges.size)
    edges._props.put("n", np.arange(edges.size, dtype=np.float64) * 3)
    edges._props.put("s", np.array([f"e{i}" for i in range(edges.size)], dtype=object))
    edges._cpp_edges()
    want, got = base_edge_properties(edges), p2._edge_properties(edges)
    assert {k: [repr(v) for v in c] for k, c in got.as_dict().items()} == \
        {k: [repr(v) for v in c] for k, c in want.as_dict().items()}
    edges._props = None
    assert p2._edge_properties(edges) is None and base_edge_properties(edges) is None
