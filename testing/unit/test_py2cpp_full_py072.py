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
"""Deep merges and the stored-row boolean against the reference bodies (67173255).

Five bodies route between compiled calls: the merge width check (``_merge_answer_width``), the deep
merge in the cells (``_native_merge_in_cells``), the labelled deep merge
(``_native_labelled_merge_in_cells``) with its row binding (``_labelled_deep_rows``), and the
stored-row boolean (``_native_boolean_in_cells``). The row binding now casts its owner and count
columns in one compiled call (``generate_owner_columns``: astype's answer where a value fits uint32,
the column named where astype wrapped); the merges keep their
columns native. Each body is compared with its 67173255 body, copied verbatim, on hierarchical,
flat, wide (int64) and bending (magnified) layouts, net-carrying receivers on one and on two
straps, and the receivers each declines; the public merges answer the same with the reference
bodies in place.
"""
import numpy as np
import pytest

import davinci
from davinci import _kernel, _port_p2_cmds as p2, cpproute
from davinci.cpproute import CppLayer
from davinci.settings import settings

import _gdsgen as g
from test_wave_c_labelled_merge import _scene, _wire_nets

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def native_route(monkeypatch):
    """The CPU run's deep route on small fixtures (test_wave_c_labelled_merge's settings)."""
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.999999)


def base_merge_answer_width(layer, handle):
    """``_merge_answer_width`` at 67173255, verbatim."""
    if layer._layout is None or getattr(layer._layout, "coord_width", "int32") == "int64":
        return
    box = handle.bbox()
    if box is not None and (min(box) < -(1 << 31) or max(box) >= 1 << 31):
        raise OverflowError("the route's merge does not fit the run's int32 width")


def base_native_merge_in_cells(layer, counted=True, projected=True):
    """``_native_merge_in_cells`` at 67173255, verbatim."""
    from davinci import flatness
    from davinci._cppcmds import _host_deep_merge
    from davinci.cpproute import count_route
    from davinci._native_builders import host_deep_generated
    from davinci.placement import host_plan

    source = layer._source
    if source is None or not flatness.prefers_deep(source):
        return None
    answer = _host_deep_merge(source)
    if answer is None and not projected:
        return None
    if answer is None:
        handle = layer._cpp_region()
        plan = host_plan(source._layout)
        frames = _kernel.port_p2_constant(handle.count(), int(plan["top"]))
        stream = _kernel.frame_run_width(handle.rings(), source.coord_dtype)
        answer = host_deep_generated(source, plan, stream, frames)
    answer._clean = True
    if counted:
        count_route("merged")
    return answer


def base_native_labelled_merge_in_cells(layer):
    """``_native_labelled_merge_in_cells`` at 67173255, verbatim (its rows bound by the reference body)."""
    from davinci import _cppresolve
    from davinci.cpproute import _key, count_route
    from davinci._native_builders import host_deep_generated
    from davinci._runcontext import resolve_threads

    held = base_labelled_deep_rows(layer)
    if held is None:
        return None
    source, plan, combined, labels = held
    got = _cppresolve.resolved(combined, 0)
    if got is None:
        return None
    rx, ry, rs, frame, pid = got
    stream, out_frame, out_label, _why = _kernel.port_p2_labelled_merge(
        _key(source), rx, ry, rs, frame, pid, labels, resolve_threads())
    if stream is None:
        return None
    answer = host_deep_generated(source, plan, (stream[0].astype(rx.dtype, copy=False),
                                                stream[1].astype(rx.dtype, copy=False), stream[2]), out_frame)
    answer._net = out_label
    answer._net_frame = layer._net_frame
    answer._clean = True
    count_route("merged")
    return answer


def base_labelled_deep_rows(layer):
    """``_labelled_deep_rows`` at 67173255, verbatim."""
    from davinci import _cppresolve, flatness
    from davinci.arrays.polygon import PolygonArray
    from davinci._native_builders import host_attributed_rows
    from davinci._runcontext import device_word
    from davinci.layer import Layer
    from davinci.placement import can_flatten_natively

    source = layer._source
    if (source is None or layer._net is None or layer._cpp_hollow() or device_word() != "cpu"
            or source._layout is None or not can_flatten_natively(source._layout)
            or not flatness.prefers_deep(source)):
        return None
    plan = _cppresolve.operand_plan(source)
    rows = host_attributed_rows(source, plan) if plan.get("_regular", True) else None
    if rows is None or rows[0].dtype != plan["s_dx"].dtype:
        return None
    x, y, sizes, owners = rows
    labels = np.asarray(layer._net)
    if labels.ndim != 1 or labels.shape[0] != sizes.shape[0]:
        return None
    combined = Layer.from_vertices(source.layer, source.datatype, x, y, sizes, layout=source._layout,
                                   polygon_array=PolygonArray(owners.astype(np.uint32),
                                                              sizes.astype(np.uint32)))
    return source, plan, combined, labels


def base_native_boolean_in_cells(left, right, op, name):
    """``_native_boolean_in_cells`` at 67173255, verbatim."""
    from davinci._cppcmds import _answered_in_cells, _host_deep_union, _holds_no_rows
    from davinci.cpproute import count_route
    from davinci.layout import design_is_flat

    if left._raw or right._raw or left._props is not None or right._props is not None:
        return None
    if (left._layout is not None and left._layout is right._layout and design_is_flat(left._layout)
            and not any(side._source is not None and _holds_no_rows(side._source)
                        for side in (left, right))  # loop-ok: two operands
            and p2._swept_as_drawn(left, right)):
        return None
    answer = None
    if op == "or" and left._source is not None and right._source is not None:
        sources = left._source, right._source
        if any(getattr(side, "_deep_rows", False) for side in sources):  # loop-ok: two operands
            answer = _host_deep_union(*sources)
            if answer is not None:
                answer._clean = True
    if answer is None:
        answer = _answered_in_cells(left, right, op, native_only=True)
    if answer is not None:
        count_route(name)
    return answer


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


def stored(out):
    """An answer's stored rows, owner columns, flags and net labels."""
    if out is None or isinstance(out, tuple):
        return out
    pa = out.polygon_array
    flags = tuple(getattr(out, k, None) for k in ("_deep_rows", "_in_cells", "_clean"))
    net = getattr(out, "_net", None)
    return (out.lay_type, out.size, listed(out._x), listed(out._y), listed(out._sizes),
            listed(pa.cell_trans_id), listed(pa.vertex_count), flags, listed(net))


def counted(call):
    """The call's answer and the route counts it added."""
    before = cpproute.route_counts()
    got = outcome(call)
    after = cpproute.route_counts()
    delta = {route: {k: v - before[route].get(k, 0) for k, v in after[route].items() if v != before[route].get(k, 0)}
             for route in after if isinstance(after[route], dict)}  # loop-ok: route kinds
    return stored(got), delta


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


LEAF = (g.boundary(1, 0, _rect(0, 0, 1000, 800)) + g.boundary(1, 0, _rect(700, 0, 1700, 800))
        + g.boundary(1, 0, [(2000, 0), (2600, 0), (2000, 600)]) + g.boundary(2, 0, _rect(200, -100, 1200, 1000)))


def layout_of(tmp_path, form):
    """A layout of LEAF placed: "hier" (quarter turns), "bent" (a magnified image), "flat" (one cell), "wide"."""
    if form == "flat":
        cells = g.structure("TOP", LEAF)
    else:
        top = g.aref("LEAF", 0, 0, 3, 2, 3000, 2000) + g.sref("LEAF", 20000, 0, angle=90)
        top += g.sref("LEAF", 0, 20000, reflect=True)
        if form == "bent":
            top += g.sref("LEAF", 40000, 0, mag=2.0)
        if form == "wide":
            top += g.path(99, 0, [(2000000000, 0), (2000000000, 10)], 2000000000)
        cells = g.structure("LEAF", LEAF) + g.structure("TOP", top)
    path = tmp_path / f"{form}.gds"
    path.write_bytes(g.library(cells))
    layout = davinci.Layout(str(path))
    if form == "wide":
        layout.read_layer(99, 0)
    return layout


class Box:
    """A handle whose only answer is its bounding box."""

    def __init__(self, box):
        self.box = box

    def bbox(self):
        return self.box


class Width:
    """A receiver whose only facts are its layout's coordinate width."""

    def __init__(self, width):
        self._layout = None if width is None else type("L", (), {"coord_width": width})()


LIMIT = 1 << 31


@pytest.mark.parametrize("width", [None, "int32", "int64"])
@pytest.mark.parametrize("box", [None, (0, 0, 10, 10), (-LIMIT, -LIMIT, LIMIT - 1, LIMIT - 1),
                                 (-LIMIT - 1, 0, 5, 5), (0, 0, LIMIT, 5), (0, -LIMIT - 1, 5, LIMIT)])
def test_merge_width_matches_the_reference(width, box):
    layer, handle = Width(width), Box(box)
    assert outcome(lambda: p2._merge_answer_width(layer, handle)) == \
        outcome(lambda: base_merge_answer_width(layer, handle))


@pytest.mark.parametrize("form", ["hier", "bent", "flat", "wide"])
@pytest.mark.parametrize("counted_flag", [True, False])
@pytest.mark.parametrize("projected", [True, False])
def test_the_deep_merge_matches_the_reference(tmp_path, form, counted_flag, projected):
    def run(body):
        receiver = CppLayer.adopt(layout_of(tmp_path, form).read_layer(1, 0))
        return counted(lambda: body(receiver, counted=counted_flag, projected=projected))

    want = run(base_native_merge_in_cells)
    assert run(p2._native_merge_in_cells) == want
    if form in ("hier", "wide") or (form == "bent" and projected):
        assert want[0] is not None and want[0][0] == "polygon", "the fixture stopped taking the deep merge"


def wire_receivers(tmp_path, form, wide, straps):
    path = tmp_path / f"wires_{form}_{wide}_{straps}.gds"
    _scene(path, form, wide, straps)
    return lambda: CppLayer.adopt(_wire_nets(path, wide))


def rows_bound(receiver, held):
    """The bound rows: the receiver's own source, the combined owner's columns and the labels."""
    if held is None:
        return None
    source, plan, combined, labels = held
    return (source is receiver._source, isinstance(plan, dict), stored(combined), listed(labels))


@pytest.mark.parametrize("form", ["hier", "flat"])
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("straps", ["one", "two"])
def test_the_labelled_rows_match_the_reference(tmp_path, form, wide, straps):
    receiver = wire_receivers(tmp_path, form, wide, straps)()
    want = outcome(lambda: rows_bound(receiver, base_labelled_deep_rows(receiver)))
    got = outcome(lambda: rows_bound(receiver, p2._labelled_deep_rows(receiver)))
    assert got == want
    if form == "hier":
        assert want is not None and want[0] is True, "the fixture stopped binding the labelled rows"
        assert got[2][5][0] == got[2][6][0] == "uint32"


@pytest.mark.parametrize("form", ["hier", "flat"])
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("straps", ["one", "two"])
def test_the_labelled_merge_matches_the_reference(tmp_path, form, wide, straps):
    receivers = wire_receivers(tmp_path, form, wide, straps)
    want = counted(lambda: base_native_labelled_merge_in_cells(receivers()))
    assert counted(lambda: p2._native_labelled_merge_in_cells(receivers())) == want
    if form == "hier":
        assert want[0] is not None, "the fixture stopped taking the labelled merge"


def test_receivers_the_labelled_rows_decline(tmp_path):
    layout = layout_of(tmp_path, "hier")
    plain = CppLayer.adopt(layout.read_layer(1, 0))
    assert plain._net is None
    assert p2._labelled_deep_rows(plain) is None and base_labelled_deep_rows(plain) is None
    receiver = wire_receivers(tmp_path, "hier", False, "one")()
    receiver._net = np.zeros(receiver.size + 1, dtype=np.int64)
    assert outcome(lambda: p2._labelled_deep_rows(receiver)) == outcome(lambda: base_labelled_deep_rows(receiver))


@pytest.mark.parametrize("form", ["hier", "flat", "wide"])
@pytest.mark.parametrize("op", ["or", "and", "not", "xor"])
@pytest.mark.parametrize("variant", ["read", "raw", "props", "same", "empty"])
def test_the_stored_row_boolean_matches_the_reference(tmp_path, form, op, variant):
    from davinci.props import Props

    def run(body):
        layout = layout_of(tmp_path, form)
        a, b = (CppLayer.adopt(layout.read_layer(n, 0)) for n in (1, 2))
        if variant == "raw":
            a = CppLayer.adopt(a.raw())
        elif variant == "props":
            a._props = Props(a.size)
            a._props.put("id", np.arange(a.size, dtype=np.float64))
        elif variant == "same":
            b = a
        elif variant == "empty":
            b = CppLayer.adopt(layout.read_layer(3, 0))
        return counted(lambda: body(a, b, op, op))

    assert run(p2._native_boolean_in_cells) == run(base_native_boolean_in_cells)


@pytest.mark.parametrize("form", ["hier", "flat", "bent", "wide"])
def test_the_public_merges_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, form):
    def run():
        layout = layout_of(tmp_path, form)
        a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
        merged = a.merged()
        return [(m.size, listed(m.x), listed(m.y), listed(m.sizes)) for m in (merged, a | b, a & b)]  # loop-ok: 3

    for name, body in (("_native_merge_in_cells", base_native_merge_in_cells),
                       ("_native_boolean_in_cells", base_native_boolean_in_cells),
                       ("_merge_answer_width", base_merge_answer_width)):  # loop-ok: three bodies
        monkeypatch.setattr(p2, name, body)
    want = outcome(run)
    monkeypatch.undo()
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.999999)
    assert outcome(run) == want
    assert not isinstance(want[0], type)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("straps", ["one", "two"])
def test_the_public_labelled_merge_answers_as_with_the_reference_bodies(tmp_path, monkeypatch, wide, straps):
    path = tmp_path / "wires.gds"
    _scene(path, "hier", wide, straps)

    def run():
        merged = _wire_nets(path, wide).merged()
        return merged.size, listed(merged.x), listed(merged.y), listed(merged.sizes), listed(merged.net_ids)

    monkeypatch.setattr(p2, "_labelled_deep_rows", base_labelled_deep_rows)
    monkeypatch.setattr(p2, "_native_labelled_merge_in_cells", base_native_labelled_merge_in_cells)
    want = outcome(run)
    monkeypatch.undo()
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.999999)
    assert outcome(run) == want
    assert not isinstance(want[0], type)


def test_the_owner_cast_answers_as_astype_and_refuses_what_it_wrapped():
    sizes = np.array([4, 2**32 - 1, 7], dtype=np.int64)
    owners = np.array([0, 5, 2**32 - 1], dtype=np.int64)
    variants, counts = _kernel.generate_owner_columns(sizes, owners)
    assert variants.dtype == counts.dtype == np.uint32
    assert variants.tolist() == owners.astype(np.uint32).tolist()
    assert counts.tolist() == sizes.astype(np.uint32).tolist()
    # astype wrapped these: the owner column is checked first, then the counts
    with pytest.raises(OverflowError, match="^variants holds a value outside uint32$"):
        _kernel.generate_owner_columns(np.array([4, 2**32 + 3], dtype=np.int64), np.array([-1, 5], dtype=np.int64))
    with pytest.raises(OverflowError, match="^sizes holds a value outside uint32$"):
        _kernel.generate_owner_columns(np.array([4, 2**32 + 3], dtype=np.int64), np.array([0, 5], dtype=np.int64))
