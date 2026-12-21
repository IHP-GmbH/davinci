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
"""The antenna properties and the component totals (PY129).

PY129 is unchanged since 67173255 but for the antenna property table's native path (added
before this run) and is interface: ``swept_totals`` turns the sweep's refusals into None;
``totals_batch_vertices`` is the memory-box rule over scalars; ``component_totals`` routes
between the sweep, the split and the merge over views of the extraction's columns;
``antenna_props`` hands the native table its nets. ``Mixin.merged`` (a net answer merged from
its registered region) was reached by no public path: the route layer composes the areas'
mixins in order and the Boolean area's ``merged`` (which never defers) comes first, as at
67173255: removed as dead code. ``host_ring_areas``, ``host_antenna_verdict``,
``antenna_values``, ``ring_areas``, ``net_areas``, ``net_totals`` and ``antenna_verdict`` were
one compiled call each with no product caller (``host_ring_areas`` and ``net_areas`` had none
at 67173255 either): removed as dead code; their 67173255 bodies are compared with the compiled
calls they made.

The 67173255 bodies, copied below, are patched in and compared: every recorded antenna answer of
``data/antenna_hier`` (gds and oas, flat and deep stacks), the antenna properties of every
antenna table a run builds read the base way (``antenna_values``' dict, then the base loop), and
each removed wrapper's body on its own inputs, refusals included. Spies show the compiled paths
answered.
"""
import numpy as np
import pytest

from davinci import _kernel, _port_p2_cmds as P2, _port_p5_cmds as P5, connectivity as connectivity_module, cpproute
from davinci.settings import settings

import _cmdantenna as ca
import _selection_scenes as scenes

pytestmark = pytest.mark.host

# the base module's names the bodies below read
host, split_totals = P5.host, P5.split_totals
_TOTALS_BATCH_VERTICES, _CPP_TOTALS_BATCH_VERTICES = P5._TOTALS_BATCH_VERTICES, P5._CPP_TOTALS_BATCH_VERTICES
_TOTALS_VERTEX_BYTES = P5._TOTALS_VERTEX_BYTES
ORACLE = ca.load("antenna_hier")


# ----------------------------------------------------- the 67173255 bodies, verbatim (docstrings cut)

def host_ring_areas(x, y, sizes):
    """``host_ring_areas`` at 67173255."""
    return _kernel.port_p5_ring_areas(host(x), host(y), host(sizes))


def host_antenna_verdict(ratio, gate, metal, diodes, dbu):
    """``host_antenna_verdict`` at 67173255."""
    return _kernel.port_p5_antenna_verdict(
        ratio, (host(gate[0]), host(gate[1]), *gate[2:]),
        (host(metal[0]), host(metal[1]), *metal[2:]),
        [(host(area), factor) for area, factor in diodes], dbu)  # loop-ok: args


def antenna_values(ratio, gate, metal, diodes, dbu, selected=None):
    """``antenna_values`` at 67173255."""
    return _kernel.port_p5_antenna_values(
        ratio, (host(gate[0]), host(gate[1]), *gate[2:]),
        (host(metal[0]), host(metal[1]), *metal[2:]),
        [(host(area), factor) for area, factor in diodes], dbu, host(selected))  # loop-ok: args


def antenna_props(values, net, keys=None):
    """``antenna_props`` at 67173255."""
    from davinci.props import Props

    out = Props(len(net))
    for name, (column, present) in values.items():  # loop-ok: properties
        # absent entries come back blanked (NaN / None), which put() keeps absent
        out.put(name, _kernel.port_p5_property_rows(column, present, host(net), host(keys)))
    return out


def swept_totals(xs, ys, ss, cs, n_comp, perimeter):
    """``swept_totals`` at 67173255."""
    try:
        # IN BATCHES OF WHOLE COMPONENTS at 1.2.0's budget (the sweep holds
        # one batch's tasks at a time; the answer does not depend on it)
        got = _kernel.component_totals(xs, ys, ss, cs, int(n_comp), bool(perimeter),
                                       batch_vertices=totals_batch_vertices(len(xs)))
    except (ValueError, TypeError, ArithmeticError, RuntimeError, MemoryError):
        return None
    return None if isinstance(got, str) else got


def totals_batch_vertices(vertices):
    """``totals_batch_vertices`` at 67173255."""
    from davinci.host import BUDGET_RESERVE
    from davinci.placement import _memory_box_bytes

    afford = max(1 << 16, int(_memory_box_bytes()) // (BUDGET_RESERVE * _TOTALS_VERTEX_BYTES))
    budget = min(_TOTALS_BATCH_VERTICES, _CPP_TOTALS_BATCH_VERTICES, afford)
    return 0 if int(vertices) <= budget else int(budget)


def ring_areas(x, y, sizes):
    """``ring_areas`` at 67173255."""
    return _kernel.port_p5_ring_areas(x, y, sizes)


def net_areas(areas, net, n_nets):
    """``net_areas`` at 67173255."""
    return _kernel.port_p5_carry_totals(areas, net, n_nets)


def net_totals(x, y, sizes, net, n_nets, where, perimeter=True):
    """``net_totals`` at 67173255."""
    del where
    return _kernel.port_p5_net_geometry(
        x, y, sizes, net, n_nets, bool(perimeter), geometry=False)[2:]


def antenna_verdict(ratio, gate, metal, diodes, dbu, where="antenna_check"):
    """``antenna_verdict`` at 67173255."""
    del where
    return host_antenna_verdict(ratio, gate, metal, diodes, dbu)


def component_totals(copies, k, n_comp, comp, perimeter=True):
    """``component_totals`` at 67173255."""
    del comp
    lo, hi = copies["cbounds"][k:k + 2]
    stream = copies["streams"][k]
    labels = host(copies["comp"])[lo:hi]
    rename = copies.get("_native_remap")
    if rename is not None:
        labels = _kernel.port_p5_gather(rename, labels)
    got = swept_totals(*stream, labels, n_comp, bool(perimeter))
    if got is None:
        got = split_totals(stream, labels, n_comp, bool(perimeter))
    if got is None:
        got = _kernel.port_p5_net_geometry(*stream, labels, n_comp,
                                           bool(perimeter), geometry=False)[2:]
    return got[0], got[1]


BASE = {"swept_totals": swept_totals, "totals_batch_vertices": totals_batch_vertices,
        "component_totals": component_totals}


# ----------------------------------------------------- the comparisons

def plain(value):
    """An answer as comparable data (floats by repr, so NaN equals NaN)."""
    if isinstance(value, dict):
        return {name: plain(item) for name, item in value.items()}  # loop-ok: columns
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]  # loop-ok: a few items
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    array = np.asarray(value)
    return (array.dtype.str, array.shape, [repr(v) for v in array.ravel().tolist()])


def result(call):
    """``("value", data)`` or ``("raised", class, text)``."""
    try:
        return ("value", plain(call()))
    except Exception as error:  # the outcome IS the class and the text
        return ("raised", type(error).__name__, str(error))


def props_data(props):
    """A property store as data: each column's values by name."""
    return {name: plain(props.column(name)) for name in props.names()}  # loop-ok: a few columns


def antenna_answers(root, container):
    """Every recorded antenna answer of the case, replayed on a fresh read under the settings of the moment."""
    found = ca.receivers(ORACLE, ca.opened(ORACLE, str(root), container))
    return {record["category"]: scenes.outcome(lambda: ca.replay(record, found))
            for record in ORACLE["answers"]}  # loop-ok: the recorded answers


@pytest.mark.parametrize("ratio", [0.0, 0.99], ids=["flat", "deep"])
@pytest.mark.parametrize("container", ca.CONTAINERS)
def test_the_antenna_answers_match_the_reference(tmp_path, monkeypatch, container, ratio):
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", ratio)
    with monkeypatch.context() as patch:
        counts = scenes.spy(patch, P5, ("component_totals", "swept_totals"))
        mine = antenna_answers(tmp_path / "mine", container)
    with monkeypatch.context() as patch:
        for name, body in BASE.items():  # loop-ok: three bodies
            patch.setattr(P5, name, body)
        theirs = antenna_answers(tmp_path / "theirs", container)
    assert mine == theirs
    assert all(answer[0] != "raised" for answer in mine.values()), mine  # loop-ok: eight answers
    if ratio:
        assert counts["component_totals answered"] >= 1, counts
    else:
        assert counts["swept_totals answered"] >= 1, counts


def test_the_unreached_net_region_merge_is_gone():
    # The route layer composes the areas' mixins in order p1, p2, ... p8; the Boolean area's merged
    # never defers, so this area's was reached by no public path (as at 67173255): removed.
    assert cpproute.CppLayer.merged is P2.Mixin.merged and "merged" not in vars(P5.Mixin)


def captured_tables(tmp_path, monkeypatch):
    """The antenna tables (their arguments) and the nets a deep and a flat run hand ``antenna_props``."""
    seen = []
    real_table, real_props = _kernel._p5_antenna_table, connectivity_module.antenna_props

    def table(*args):
        seen.append([args])
        return real_table(*args)

    def props(values, net, keys=None):
        seen[-1].append(net)
        return real_props(values, net, keys)
    with monkeypatch.context() as patch:
        patch.setattr(_kernel, "_p5_antenna_table", table)
        patch.setattr(connectivity_module, "antenna_props", props)
        for ratio in (0.0, 0.99):  # loop-ok: both routes
            patch.setattr(settings, "flat_ratio_force_flattening", ratio)
            antenna_answers(tmp_path / f"run{ratio}", "gds")
    return seen


def test_the_antenna_properties_match_the_base_reading(tmp_path, monkeypatch):
    seen = captured_tables(tmp_path, monkeypatch)
    assert len(seen) >= 2 and all(len(entry) == 2 for entry in seen), seen  # loop-ok: a few runs
    for args, net in seen:  # loop-ok: a few tables
        mine = props_data(P5.antenna_props(_kernel._p5_antenna_table(*args), net))
        assert mine == props_data(antenna_props(antenna_values(*args), net))
        assert mine
        # the removed wrappers' bodies against the compiled calls they made
        assert result(lambda: _kernel.port_p5_antenna_values(*args)) == result(lambda: antenna_values(*args))
        for base in (antenna_verdict, host_antenna_verdict):  # loop-ok: two bodies
            assert result(lambda: _kernel.port_p5_antenna_verdict(*args)) == result(lambda: base(*args))


RINGS = (np.array([0, 10, 10, 0, 20, 30, 30, 20, 0, 4, 0], np.int64),
         np.array([0, 0, 10, 10, 0, 0, 5, 5, 20, 20, 24], np.int64))
SIZES = [np.array([4, 4, 3], np.int64), np.array([4, 4, 2], np.int64), np.array([4, 7], np.int64),
         np.zeros(0, np.int64)]


def geometry(x, y, sizes, net, n_nets, perimeter=True):
    """The compiled net measure the removed ``net_totals`` made."""
    return _kernel.port_p5_net_geometry(x, y, sizes, net, n_nets, perimeter, geometry=False)[2:]


@pytest.mark.parametrize("sizes", SIZES, ids=["three rings", "short", "two rings", "none"])
def test_the_removed_wrappers_bodies_answer_as_their_compiled_calls(sizes):
    x, y = (RINGS[0], RINGS[1]) if sizes.size else (RINGS[0][:0], RINGS[1][:0])
    net = np.arange(len(sizes), dtype=np.int64) % 2
    pairs = [(lambda: _kernel.port_p5_ring_areas(x, y, sizes), lambda: host_ring_areas(x, y, sizes)),
             (lambda: _kernel.port_p5_ring_areas(x, y, sizes), lambda: ring_areas(x, y, sizes)),
             (lambda: _kernel.port_p5_ring_areas(x.astype(np.int32), y.astype(np.int32), sizes),
              lambda: ring_areas(x.astype(np.int32), y.astype(np.int32), sizes)),
             (lambda: geometry(x, y, sizes, net, 2), lambda: net_totals(x, y, sizes, net, 2, "w")),
             (lambda: geometry(x, y, sizes, net, 2, False), lambda: net_totals(x, y, sizes, net, 2, "w", False)),
             (lambda: geometry(x, y, sizes, net + 5, 2), lambda: net_totals(x, y, sizes, net + 5, 2, "w"))]
    areas = result(lambda: ring_areas(x, y, sizes))
    if areas[0] == "value":
        column_of = ring_areas(x, y, sizes)
        pairs += [(lambda: _kernel.port_p5_carry_totals(column_of, net, 2), lambda: net_areas(column_of, net, 2)),
                  (lambda: _kernel.port_p5_carry_totals(column_of, net, 0), lambda: net_areas(column_of, net, 0))]
    for mine, theirs in pairs:  # loop-ok: the bodies
        assert result(mine) == result(theirs)
    assert (areas[0] == "value") == (int(sizes.sum()) == len(x)), areas


def test_the_removed_wrappers_are_gone():
    gone = ("host_ring_areas", "host_antenna_verdict", "antenna_values", "ring_areas", "net_areas",
            "net_totals", "antenna_verdict")
    assert not [name for name in gone if hasattr(P5, name)]  # loop-ok: seven names
