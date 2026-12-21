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
"""Edge and reference joins and net columns against the reference bodies (67173255).

Every body of this group stays interface (each step one compiled call); the ones that changed
since the reference -- native-owned columns and row slots -- are compared with their 67173255
bodies, copied verbatim: the edge join's provenance, the shared reference join and the three
net-column bodies, on deep reads with a net column, references and merges. (The deep edge input
serves deep edge command answers only; their existing tests run it.)
"""
import numpy as np
import pytest

import davinci
from davinci import _kernel, _port_p2_cmds as p2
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


def base_edge_join_metadata(left, right, out):
    """``_edge_join_metadata`` at 67173255, verbatim."""
    from davinci.arrays import EdgeArray
    from davinci.cpproute import _copy_slots
    from davinci.layer import Layer

    a, b = left.edge_array, right.edge_array
    aid, bid = a.poly_id, b.poly_id
    if left._source is not None and left._rings is not None:
        aid = _kernel.port_p2_compose_rows(aid, left._rings)
    if right._source is not None and right._rings is not None:
        bid = _kernel.port_p2_compose_rows(bid, right._rings)
    same = (left._edge_owner_id == right._edge_owner_id
            if left._edge_owner_id is not None or right._edge_owner_id is not None
            else (left._layer, left._datatype) == (right._layer, right._datatype))
    ids = _kernel.port_p2_join_column(aid, bid, same)
    out._cpp_materialise()
    array = out._edge_array
    full = Layer("edge", out._layer, out._datatype,
                 edge_array=EdgeArray(ids, array.x1, array.y1, array.x2, array.y2), layout=out._layout)
    full._edge_owner_id = left._edge_owner_id
    full._register(out._layout.store, is_original=False)
    _copy_slots(full, out)


def base_shared_join(left, right):
    """``_shared_join`` at 67173255, verbatim."""
    from davinci.layer import Layer

    if not left._lay_type.startswith("polygon"):
        return None
    if not (left.is_ref and right.is_ref and left._ref_base_id == right._ref_base_id):
        return None
    if left._props is not None or right._props is not None:
        return None
    rows = _kernel.port_p2_join_indices(left.index_ref, right.index_ref)
    if rows is None:
        return None
    out = Layer(left._lay_type, left._layer, left._datatype, layout=left._layout)
    out._ref_base_id, out._index_ref = left._ref_base_id, rows
    out._edge_owner_id, out._clean = left._edge_owner_id, left._clean and right._clean
    out._raw = left._raw
    return out


def base_native_net_values(layer):
    """``_native_net_values`` at 67173255, verbatim."""
    from davinci._cppcmds import projected_deep
    from davinci.placement import _stored_rings, layout_tree, _memory_box_bytes

    values = layer._net
    if layer._source is not None and layer._rings is not None and layer._lay_type.startswith("edge"):
        return _kernel.port_p2_compose_rows(values, layer._rings)
    if not layer._cpp_hollow() and projected_deep(layer._source):
        columns = _stored_rings(layer._source)
        _, _, _, rows = layout_tree(layer._layout).expand(
            *columns, with_source=True, host=True, threads=1, budget=_memory_box_bytes())
        return _kernel.port_p2_compose_rows(values, rows)
    return values


def base_reference_net_column(layer, rows, out):
    """``_reference_net_column`` at 67173255, verbatim (its net values the reference body's)."""
    if layer._net is not None:
        out._net = _kernel.port_p2_compose_rows(base_native_net_values(layer), rows)
        out._net_frame = layer._net_frame


def base_merged_net_column(layer, source, merged, out, contributors=None):
    """``_merged_net_column`` at 67173255, verbatim (its net values the reference body's)."""
    if layer._net is None:
        return
    values = base_native_net_values(layer)
    rows = _kernel.port_p2_merge_members(source, merged, contributors)
    out._net = _kernel.port_p2_compose_rows(values, rows)
    out._net_frame = layer._net_frame


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


BODY = (g.boundary(1, 0, _rect(0, 0, 1000, 800)) + g.boundary(1, 0, _rect(700, 0, 1700, 800))
        + g.boundary(1, 0, [(2000, 0), (2600, 0), (2000, 600)]) + g.boundary(1, 0, _rect(3000, 0, 3500, 500))
        + g.boundary(2, 0, _rect(200, -100, 1200, 1000)) + g.boundary(2, 0, _rect(4000, 0, 5000, 1000)))


def layout_of(tmp_path, deep=True):
    if deep:
        cells = g.structure("LEAF", BODY) + g.structure(
            "TOP", g.aref("LEAF", 0, 0, 3, 3, 10000, 10000) + g.sref("LEAF", 100000, 0, angle=90)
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


def edge_view(layer):
    ea = layer.edge_array
    return (layer.lay_type, layer.size, layer._edge_owner_id,
            tuple(listed(getattr(ea, n)) for n in ("poly_id", "x1", "y1", "x2", "y2")))


@pytest.mark.parametrize("pair", ["deep + deep", "deep + reference", "same layer", "flat + flat"])
def test_the_edge_join_provenance_matches_the_reference(tmp_path, monkeypatch, pair):
    def run():
        layout = layout_of(tmp_path, deep=pair != "flat + flat")
        a, b = layout.read_layer(1, 0).to_edges(), layout.read_layer(2, 0).to_edges()
        if pair == "deep + reference":
            b = b.interacting(layout.read_layer(1, 0))
        elif pair == "same layer":
            b = a
        return edge_view(a.join(b))

    monkeypatch.setattr(p2, "_edge_join_metadata", base_edge_join_metadata)
    want = outcome(run)
    monkeypatch.undo()
    deep_cpp_route(monkeypatch)
    assert outcome(run) == want
    # a deep edge read joined with a reference into another edge read is refused alike by both
    assert isinstance(want[0], type) == (pair == "deep + reference")


def test_the_shared_reference_join_matches_the_reference(tmp_path):
    from davinci.cpproute import CppLayer

    layout = layout_of(tmp_path)
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    inside, outside = CppLayer.adopt(a.interacting(b)), CppLayer.adopt(a.not_interacting(b))
    for left, right in ((inside, outside), (outside, inside), (inside, inside), (inside, CppLayer.adopt(b))):  # loop-ok: pairs
        want, got = outcome(lambda: base_shared_join(left, right)), outcome(lambda: p2._shared_join(left, right))
        assert shared_view(got) == shared_view(want)


def shared_view(out):
    if out is None or isinstance(out, tuple):
        return out
    return out._lay_type, out._ref_base_id, listed(out._index_ref), out._clean, out._raw, out._edge_owner_id


NET_BODIES = (("_native_net_values", base_native_net_values), ("_reference_net_column", base_reference_net_column),
              ("_merged_net_column", base_merged_net_column))
NET_COMMANDS = {
    "interacting": lambda a, b: a.interacting(b),
    "not_interacting": lambda a, b: a.not_interacting(b),
    "merged": lambda a, b: a.merged(),
    "and": lambda a, b: a.and_(b),
    "split_if": lambda a, b: a.split_if("shape.area > 0.3")[0],
}


@pytest.mark.parametrize("deep", [True, False])
@pytest.mark.parametrize("command", sorted(NET_COMMANDS))
def test_net_columns_match_the_reference(tmp_path, monkeypatch, deep, command):
    def run():
        layout = layout_of(tmp_path, deep)
        a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
        a._net = (np.arange(a.size, dtype=np.int64) * 3) % 5
        out = NET_COMMANDS[command](a, b)
        net = getattr(out, "_net", None)
        return out.lay_type, out.size, listed(net), repr(getattr(out, "_net_frame", None))

    for name, body in NET_BODIES:  # loop-ok: three bodies
        monkeypatch.setattr(p2, name, body)
    want = outcome(run)
    monkeypatch.undo()
    deep_cpp_route(monkeypatch)
    assert outcome(run) == want
