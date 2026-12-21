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
"""The antenna check, its violating metal, its kept totals and the split totals (PY130).

PY130 is unchanged since 67173255 but for two changes made before this run: ``antenna_check``
takes the extraction's lock (``_session_command``) and builds its report values as the native
antenna table rather than ``port_p5_antenna_values``' dict. All of it is interface:
``antenna_check`` parses the user's operands, ratio and diodes and routes between compiled calls
(totals, verdict, violating metal, answer); ``_native_stream`` / ``_native_geometry`` read and
cache one compiled stream or geometry per layer; ``_violating_metal`` is one gather and one
compiled per-net merge over views; ``_keep_native_totals`` keeps per-net totals on the
extraction's record (Python-object state); ``split_totals`` routes a sloped layer between the
compiled sweep and merge and turns their refusals into None.

The 67173255 bodies, copied below (the antenna check wrapped in today's lock, which the binding
adds to every declaration-reading command), are patched in with PY129's base ``antenna_props``
(the base check hands it ``port_p5_antenna_values``' dict) and compared: every recorded antenna
answer of ``data/antenna_hier`` (gds and oas, flat and deep stacks), the totals each extraction
keeps, the refusals of malformed ratios, operands and diodes, the violating metal of a direct
stream at both widths, and the split totals of sloped scenes (with their work counters).
"""
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _kernel, _port_p5_cmds as P5, connectivity as connectivity_module
from davinci.settings import settings

import _cmdantenna as ca
import _selection_scenes as scenes
from test_component_totals_split import _box, _sloped_scene, _stream
from test_py2cpp_full_py129 import ORACLE, antenna_props, plain, result, totals_batch_vertices

pytestmark = pytest.mark.host

# the base modules' names the bodies below read
host, interface_view, exact_fraction = P5.host, P5.interface_view, P5.exact_fraction
_column, _operand, _diode = P5.column, connectivity_module._operand, connectivity_module._diode
SPLIT_COUNTS = P5.SPLIT_COUNTS
Connectivity = connectivity_module.Connectivity


# ----------------------------------------------------- the 67173255 bodies, verbatim (docstrings cut)

def _native_stream(self, k):
    """``Connectivity._native_stream`` at 67173255."""
    return self._answer_rings(k)()


def _native_geometry(self, layer, perimeter=True):
    """``Connectivity._native_geometry`` at 67173255."""
    k = self._index_of(layer, "nets")
    key = ("native", k, bool(perimeter))
    got = self._merged.get(key)
    if got is None:
        x, y, sizes, net = self._native_stream(k)
        got = _kernel.port_p5_net_geometry(x, y, sizes, net, self._n_nets, perimeter, own=True)
        self._merged[key] = got
    return got


def antenna_check(self, gate, metal, ratio, *diodes):
    """``Connectivity.antenna_check`` at 67173255."""
    from davinci import cpproute
    from davinci.cpproute import CppLayer, _key

    g, m = _operand(gate, "gate"), _operand(metal, "metal")
    ratio = exact_fraction(ratio, "antenna_check ratio")
    specs = [_diode(item, i) for i, item in enumerate(diodes, 4)]  # loop-ok: args
    self._ensure_extracted()
    gate_totals = self._native_totals(g.layer, bool(g.perimeter_factor))
    metal_totals = self._native_totals(m.layer, bool(m.perimeter_factor))
    self._keep_native_totals(g.layer, (None, None, *gate_totals), bool(g.perimeter_factor))
    gt = (gate_totals[0], gate_totals[1], g.area_factor, g.perimeter_factor)
    mt = (metal_totals[0], metal_totals[1], m.area_factor, m.perimeter_factor)
    diode_totals = [self._native_totals(lay, False) for lay, _fac in specs]  # loop-ok: args
    dt = [(totals[0], fac) for totals, (_lay, fac) in zip(diode_totals, specs)]  # loop-ok: args
    for (lay, _fac), totals in zip(specs, diode_totals):  # loop-ok: diode layers
        self._keep_native_totals(lay, (None, None, *totals), False)
    verdict = _kernel.port_p5_antenna_verdict(ratio, gt, mt, dt, int(self._layout.dbu))
    stream, ring_net = self._violating_metal(m.layer, verdict)
    if len(ring_net) == 0:
        cpproute.count_route("antenna_check")
        zero = _kernel.port_p5_components([], [], 0)[0]
        out = CppLayer.born("polygon", m.layer, _kernel.Region.from_rings(_key(m.layer), zero, zero, zero, merge=False))
        out._net, out._net_frame = interface_view(zero), self._net_frame
        return out.select(zero)
    out = CppLayer.born("polygon", m.layer, _kernel.Region.from_rings(_key(m.layer), *stream, merge=False))
    out._net = interface_view(ring_net)
    out._net_frame = self._net_frame
    values = _kernel.port_p5_antenna_values(ratio, gt, mt, dt, int(self._layout.dbu))
    out._props = antenna_props(values, out._net)
    cpproute.count_route("antenna_check")
    return out


def _violating_metal(self, layer, verdict):
    """``Connectivity._violating_metal`` at 67173255."""
    x, y, sizes, net = self._native_stream(self._index_of(layer, "antenna_check"))
    sizes, net = np.asarray(host(sizes)), np.asarray(host(net))
    keep = _kernel.facade_wanted_rows(net, host(verdict))
    if len(keep) != len(net):
        x, y, sizes, _offsets = _kernel.facade_gather_rings(host(x), host(y), sizes, keep)
        net = _kernel.facade_column(net, rows=keep)
    got = _kernel.port_p5_net_geometry(x, y, sizes, net, self._n_nets, False, own=True, wanted=verdict)
    return got[0], got[1]


def _keep_native_totals(self, layer, geometry, perimeter):
    """``Connectivity._keep_native_totals`` at 67173255."""
    if self._copies is None:
        return
    k = self._index_of(layer, "antenna_check")
    previous = self._copies.get("kept_totals", {}).get(k)
    if previous is not None and previous[2] and not perimeter:
        self._copies.setdefault("carried_layers", set()).add(k)
        return
    self._copies.setdefault("kept_totals", {})[k] = (
        _column(geometry[2]), _column(geometry[3]) if perimeter else None, perimeter)
    self._copies.setdefault("carried_layers", set()).add(k)


def split_totals(stream, labels, n_comp, perimeter):
    """``split_totals`` at 67173255 (its long comment cut)."""
    x, y, sizes = stream
    sloped, near = _kernel.component_ring_split(x, y, sizes, labels)
    manhattan, rest, counts = _kernel.facade_split_masks(sloped, near)
    if not counts[0]:
        return None
    budget = totals_batch_vertices(len(x))
    zeros = _kernel.facade_sequence(n_comp)
    try:
        swept = _kernel.component_totals(x, y, sizes, labels, n_comp, perimeter,
                                         batch_vertices=budget, take=manhattan)
        shared = (_kernel.component_totals(x, y, sizes, labels, n_comp, perimeter,
                                           batch_vertices=budget, take=near)
                  if counts[1] else (zeros, zeros))
        # A SWEEP THAT DECLINES leaves M or S to the C++ MERGE, as 1.2.0 did.
        if isinstance(swept, str):
            swept = _kernel.component_merged_totals(x, y, sizes, labels, n_comp, perimeter,
                                                    take=manhattan, batch_vertices=budget)
        if isinstance(shared, str):
            shared = _kernel.component_merged_totals(x, y, sizes, labels, n_comp, perimeter,
                                                     take=near, batch_vertices=budget)
    except (ValueError, TypeError, ArithmeticError, RuntimeError, MemoryError):
        return None
    merged = _kernel.component_merged_totals(x, y, sizes, labels, n_comp, perimeter,
                                             take=rest, batch_vertices=budget)
    SPLIT_COUNTS["calls"] += 1
    SPLIT_COUNTS["swept_rings"] += int(counts[2])
    SPLIT_COUNTS["merged_rings"] += int(counts[3])
    area = _kernel.facade_split_combine(swept[0], shared[0], merged[0])
    if not perimeter:
        return area, zeros
    return area, _kernel.facade_split_combine(swept[1], shared[1], merged[1])


METHODS = {"_native_stream": _native_stream, "_native_geometry": _native_geometry,
           "antenna_check": _kernel._session_command(antenna_check), "_violating_metal": _violating_metal,
           "_keep_native_totals": _keep_native_totals}


# ----------------------------------------------------- the comparisons

REFUSALS = {"ratio word": lambda s, f: s.antenna_check(f["g"], f["m1"], "x"),
            "ratio bool": lambda s, f: s.antenna_check(f["g"], f["m1"], True),
            "ratio nan": lambda s, f: s.antenna_check(f["g"], f["m1"], float("nan")),
            "gate word": lambda s, f: s.antenna_check("g", f["m1"], 25),
            "metal none": lambda s, f: s.antenna_check(f["g"], None, 25),
            "diode word": lambda s, f: s.antenna_check(f["g"], f["m1"], 25, "d1"),
            "diode factor": lambda s, f: s.antenna_check(f["g"], f["m1"], 25, (f["d1"], "two"))}


def kept_of(stack):
    """The totals an extraction keeps for later stages, as data."""
    copies = stack._copies
    if not copies:
        return None
    carried = copies.get("carried_layers")
    kept = {k: (plain(host(area)), None if length is None else plain(host(length)), flag)
            for k, (area, length, flag) in (copies.get("kept_totals") or {}).items()}  # loop-ok: a few layers
    return kept, None if carried is None else sorted(carried)


def run(root, container):
    """Every recorded answer, the kept totals and the refusals, on a fresh read of the case."""
    found = ca.receivers(ORACLE, ca.opened(ORACLE, str(root), container))
    out = {record["category"]: scenes.outcome(lambda: ca.replay(record, found))
           for record in ORACLE["answers"]}  # loop-ok: the recorded answers
    out["kept"] = {stage: kept_of(stack) for stage, stack in found["stacks"].items()}  # loop-ok: stages
    out.update({name: scenes.outcome(lambda: call(found["stacks"][1], found))
                for name, call in REFUSALS.items()})  # loop-ok: the refusals
    return out


@pytest.mark.parametrize("ratio", [0.0, 0.99], ids=["flat", "deep"])
@pytest.mark.parametrize("container", ca.CONTAINERS)
def test_the_antenna_check_answers_as_the_reference(tmp_path, monkeypatch, container, ratio):
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", ratio)
    with monkeypatch.context() as patch:
        counts = scenes.spy(patch, Connectivity, ("_violating_metal", "_keep_native_totals"))
        mine = run(tmp_path / "mine", container)
    with monkeypatch.context() as patch:
        for name, body in METHODS.items():  # loop-ok: five bodies
            patch.setattr(Connectivity, name, body)
        ran = scenes.spy(patch, Connectivity, tuple(METHODS))
        theirs = run(tmp_path / "theirs", container)
    assert mine == theirs
    # a check with no violating net answers an empty selection (a polygon reference)
    assert all(mine[record["category"]][0] in ("polygon", "polygon_ref") for record in ORACLE["answers"]), mine  # loop-ok
    assert all(mine[name][0] == "raised" for name in REFUSALS), mine  # loop-ok: the refusals
    assert counts["_violating_metal answered"] >= 1 and counts["_keep_native_totals"] >= 1, counts
    # the flat route measures without a perimeter through _native_geometry; the deep one by component
    assert all(ran[name] >= 1 for name in METHODS if not (ratio and name == "_native_geometry")), ran  # loop-ok
    assert any(kept is not None for kept in mine["kept"].values()) or not ratio, mine["kept"]  # loop-ok


@pytest.mark.parametrize("verdict", [[0, 0], [1, 0], [0, 1], [1, 1]])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_the_violating_metal_answers_as_the_reference(verdict, dtype):
    x, y, sizes, nets = _stream([_box(0, 0, 10, 10), _box(20, 0, 30, 10), _box(2, 2, 8, 8), _box(5, 5, 12, 12)],
                                [0, 1, 0, 1])
    receiver = SimpleNamespace(_n_nets=2, _index_of=lambda *args: 0,
                               _native_stream=lambda k: (x.astype(dtype), y.astype(dtype), sizes, nets))
    flags = np.asarray(verdict, dtype=np.uint8)
    mine = result(lambda: Connectivity._violating_metal(receiver, object(), flags))
    assert mine == result(lambda: _violating_metal(receiver, object(), flags))
    assert mine[0] == "value"


SPLIT_SCENES = {
    "one sloped": ([[(5, 2), (17, 8), (9, 9)], _box(0, 0, 10, 10), _box(100, 0, 110, 10), _box(4, 4, 7, 7)],
                   [0, 0, 0, 1], 2),
    "manhattan": ([_box(0, 0, 10, 10), _box(5, 5, 20, 20)], [0, 0], 1),
    "sloped alone": ([[(0, 0), (10, 3), (4, 9)]], [0], 1),
}


@pytest.mark.parametrize("perimeter", [False, True])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("name", [*SPLIT_SCENES, "seed 0", "seed 3", "seed 7"])
def test_the_split_totals_answer_as_the_reference(name, dtype, perimeter):
    if name.startswith("seed"):
        x, y, sizes, comp = _sloped_scene(int(name.split()[1]))
        n_comp = 12
    else:
        rings, labels, n_comp = SPLIT_SCENES[name]
        x, y, sizes, comp = _stream(rings, labels)
    stream = x.astype(dtype), y.astype(dtype), sizes
    before = dict(SPLIT_COUNTS)
    theirs = result(lambda: split_totals(stream, comp, n_comp, perimeter))
    middle = dict(SPLIT_COUNTS)
    mine = result(lambda: P5.split_totals(stream, comp, n_comp, perimeter))
    assert mine == theirs
    assert {k: SPLIT_COUNTS[k] - middle[k] for k in before} == {k: middle[k] - before[k] for k in before}  # loop-ok
    assert (mine == ("value", None)) == (name == "manhattan"), mine
