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
"""The per-frame deep sizing against the reference body (67173255).

``_native_sized_in_cells`` routes on layer state around compiled calls: the held shrink, the plan's
regularity, the resolve at the sizing halo and one per-frame sizing. Its answer columns stay
native at the run's width (the reference cast them back in NumPy). The body is compared with its
67173255 body, copied verbatim, on hierarchical, flat, wide (int64) and magnified layouts, for
growth, shrink, two offsets, every corner mode and the receivers it declines (raw, properties, a
reference, a flat design); the public ``sized`` answers the same with the reference body in place.
"""
import numpy as np
import pytest

from davinci import _kernel, _port_p2_cmds as p2, cpproute
from davinci._cppops import size_args
from davinci.cpproute import CppLayer
from davinci.settings import settings

from test_py2cpp_full_py072 import counted, layout_of, listed, outcome

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def native_route(monkeypatch):
    """The CPU run's deep route on small fixtures."""
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.999999)


def base_native_sized_in_cells(layer, parsed):
    """``_native_sized_in_cells`` at 67173255, verbatim."""
    from davinci import _cppresolve, flatness
    from davinci._cppfilters import _shrunk_from_held
    from davinci.cpproute import _key, count_route
    from davinci._native_builders import host_deep_generated
    from davinci.placement import can_flatten_natively, host_plan

    source = layer._source
    if (source is None or layer._raw or layer._props is not None
            or source.is_ref or not flatness.prefers_deep(source)
            or not can_flatten_natively(source._layout)):
        return None
    shrunk = _shrunk_from_held(layer, *parsed)
    if shrunk is not None:
        return layer._cpp_answer("sized", shrunk)
    plan = host_plan(source._layout)
    dx, dy, mode = parsed
    if not _kernel.port_p2_regular_sizing(plan, dx, dy):
        return None
    got = _cppresolve.resolved(source, 2 * max(dx, dy, 0))
    if got is None:
        return None
    x, y, sizes, frame, _ = got
    answer, out_frame, _ = _kernel.sized_per_frame(_key(layer), x, y, sizes, frame, dx, dy, mode)
    if answer is None:
        return None
    stream = (np.asarray(answer[0], dtype=x.dtype), np.asarray(answer[1], dtype=y.dtype), answer[2])
    result = host_deep_generated(source, plan, stream, out_frame)
    count_route("sized")
    return result


ARGS = [(0.1,), (0.25, 0.05), (0.0,), (-0.05,), (-0.05, -0.02), (0.1, -0.05),
        (0.1, "diamond_limit"), (0.1, "octagon_limit"), (0.1, "square_limit"), (0.1, "acute_limit"),
        (0.1, "no_limit")]


def receiver_of(layout, variant):
    """A polygon receiver of layer 1: read, raw, with properties, or a reference into the read."""
    from davinci.props import Props

    a = CppLayer.adopt(layout.read_layer(1, 0))
    if variant == "raw":
        return CppLayer.adopt(a.raw())
    if variant == "props":
        a._props = Props(a.size)
        a._props.put("id", np.arange(a.size, dtype=np.float64))
    elif variant == "reference":
        return CppLayer.adopt(a.interacting(CppLayer.adopt(layout.read_layer(2, 0))))
    return a


@pytest.mark.parametrize("form", ["hier", "flat", "wide", "bent"])
@pytest.mark.parametrize("args", ARGS)
def test_the_frame_sizing_matches_the_reference(tmp_path, form, args):
    def run(body):
        layout = layout_of(tmp_path, form)
        receiver = receiver_of(layout, "read")
        return counted(lambda: body(receiver, size_args(receiver, args)))

    want = run(base_native_sized_in_cells)
    assert run(p2._native_sized_in_cells) == want
    if form in ("hier", "wide") and args == (0.1,):
        assert want[0] is not None and want[0][0] == "polygon", "the fixture stopped taking the frame sizing"


@pytest.mark.parametrize("variant", ["raw", "props", "reference"])
@pytest.mark.parametrize("args", [(0.1,), (-0.05,)])
def test_the_receivers_it_declines_match_the_reference(tmp_path, variant, args):
    def run(body):
        receiver = receiver_of(layout_of(tmp_path, "hier"), variant)
        return counted(lambda: body(receiver, size_args(receiver, args)))

    assert run(p2._native_sized_in_cells) == run(base_native_sized_in_cells)


@pytest.mark.parametrize("form", ["hier", "flat", "wide", "bent"])
@pytest.mark.parametrize("args", [(0.1,), (0.25, 0.05), (-0.05,), (0.1, "square_limit")])
def test_the_public_sizing_answers_as_with_the_reference_body(tmp_path, monkeypatch, form, args):
    def run():
        out = layout_of(tmp_path, form).read_layer(1, 0).sized(*args)
        return (out.size, listed(out.x), listed(out.y), listed(out.sizes),
                cpproute.route_counts()["cpp"].get("sized", 0))

    monkeypatch.setattr(p2, "_native_sized_in_cells", base_native_sized_in_cells)
    before = cpproute.route_counts()["cpp"].get("sized", 0)
    want = outcome(run)
    monkeypatch.undo()
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", 0.999999)
    middle = cpproute.route_counts()["cpp"].get("sized", 0)
    got = outcome(run)
    assert not isinstance(want[0], type)
    assert got[:4] == want[:4]
    assert got[4] - middle == want[4] - before


def test_the_answer_keeps_the_run_width(tmp_path):
    for form, width in (("hier", "int32"), ("wide", "int64")):  # loop-ok: two widths
        receiver = receiver_of(layout_of(tmp_path, form), "read")
        out = p2._native_sized_in_cells(receiver, size_args(receiver, (0.1,)))
        assert out is not None
        assert listed(out._x)[0] == listed(out._y)[0] == width
