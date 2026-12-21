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
"""``evaluate_nets`` and the per-net totals, primary rings and written columns it reads (PY131).

PY131 is unchanged since 67173255 but for changes made before this run: ``evaluate_nets`` takes
the extraction's lock, the evaluator's written and skip columns are kept native
(``_retain`` / ``_retain_skip``, put by ``_p5_put_written``), and ``_native_totals`` caches the
host totals it returns rather than a native copy of them. All of it is interface:
``evaluate_nets`` checks the user's arguments and the accumulator and wraps the answer;
``_native_program`` hands the parsed program to the compiled evaluator and translates its
ValueError; ``_native_totals`` / ``_native_primary`` keep per-net totals and primary rings on
the extraction's record (Python-object state) around compiled calls; ``_native_written`` puts
the compiled columns into a property store.

The 67173255 bodies, copied below (the command wrapped in today's lock), are patched in and
compared on the ``data/antenna_hier`` case (gds and oas, flat and deep stacks): a ratio, a diode
flag accumulated into it (the primary's totals read back from the cache), perimeters, a program
that skips, variables, and the refusals (an accumulator with a skipping program, an
accumulator over another primary, secondary layers not in a dict, a syntax error, an unknown
name, a division by zero). Spies show every base body ran.
"""
import pytest

from davinci import _kernel, _port_p5_cmds as P5, connectivity as connectivity_module
from davinci.settings import settings

import _cmdantenna as ca
import _selection_scenes as scenes
from test_py2cpp_full_py129 import ORACLE

pytestmark = pytest.mark.host

# the base module's names the bodies below read
host, interface_view, _column, _columns = P5.host, P5.interface_view, P5.column, P5.columns
MATERIALISED_ACCUMULATORS = connectivity_module.MATERIALISED_ACCUMULATORS
Connectivity = connectivity_module.Connectivity


# ----------------------------------------------------- the 67173255 bodies, verbatim (docstrings cut)

def _native_totals(self, layer, perimeter):
    """``Connectivity._native_totals`` at 67173255."""
    from davinci._port_p5_cmds import component_totals, swept_totals

    k = self._index_of(layer, "evaluate_nets")
    key = ("totals", k, perimeter)
    got = self._merged.get(key)
    if got is not None:
        return got
    kept = self._copies.setdefault("kept_totals", {}) if self._deep else {}
    previous = kept.get(k)
    if previous is not None and (previous[2] or not perimeter):
        got = (host(previous[0]), _kernel.facade_sequence(self._n_nets)
               if previous[1] is None else host(previous[1]))
    elif self._deep:
        got = component_totals(
            self._copies, k, self._n_nets, self._copies["comp"], perimeter=perimeter)
        got = host(got[0]), host(got[1])
        kept[k] = _column(got[0]), _column(got[1]) if perimeter else None, perimeter
    else:
        x, y, sizes, net = self._native_stream(k)
        got = (swept_totals(x, y, sizes, net, self._n_nets, True)
               if perimeter else None)
        if got is None:
            got = self._native_geometry(layer, perimeter)[2:]
    self._merged[key] = _columns(got)
    return got


def _native_primary(self, layer, perimeter=False):
    """``Connectivity._native_primary`` at 67173255."""
    from davinci._port_p5_cmds import _HOLD_PRIMARY

    k = self._index_of(layer, "evaluate_nets")
    held = (self._copies.get("primary_rings", {}).get(k)
            if self._deep and _HOLD_PRIMARY[0] else None)
    if held is None:
        stream, net, _area, _boundary = self._native_geometry(layer, False)
        order = _kernel.port_p5_ring_order(*stream, _kernel.facade_sequence(len(net)))
        stream = _kernel.port_p5_take_rings(*stream, order)
        net = _kernel.port_p5_gather(net, order)
        held = {"stream": _columns(stream), "net": _column(net),
                "area": _column(_kernel.port_p5_ring_areas(*stream))}
        if self._deep:
            plan = self._copies["plan"]
            held["ctid"] = _column(_kernel.facade_sequence(len(net), value=int(plan["ident"][int(plan["top"])])))
            if _HOLD_PRIMARY[0]:
                self._copies.setdefault("primary_rings", {})[k] = held
    totals = self._native_totals(layer, perimeter)
    if self._deep:
        self._copies.setdefault("carried_layers", set()).add(k)
    return held["stream"], host(held["net"]), *totals


def _native_written(self, written, size, into):
    """``Connectivity._native_written`` at 67173255."""
    from davinci.props import Props

    if not written and (into is None or into._props is None):
        return None
    # the store is native (davinci.props): its columns are written
    # through put(), never through the read-only _cols / _kinds views
    out = into._props.copy() if into is not None and into._props is not None else Props(size)
    for name, column in written.items():  # loop-ok: properties
        out.put(name, column)
    return out


def _native_program(self, program, primary, secondary, variables):
    """``Connectivity._native_program`` at 67173255."""
    perimeter = "perimeter" in program.source
    stream, net, area, boundary = self._native_primary(primary, perimeter)
    totals = {str(name): self._native_totals(layer, perimeter)  # loop-ok: layers
              for name, layer in secondary.items()}
    from davinci.expressions import ExpressionError

    try:
        written, skipped = _kernel.port_p5_evaluate_nets(
            program.tree, net, area, boundary, totals, int(self._layout.dbu), variables)
    except ValueError as exc:
        raise ExpressionError(str(exc)) from exc
    return stream, net, written, skipped


def evaluate_nets(self, primary_layer, secondary_layers, expression,
                  variables=None, into=None):
    """``Connectivity.evaluate_nets`` at 67173255."""
    from davinci import cpproute
    from davinci.cpproute import CppLayer, _key
    from davinci.expressions import compile_expression

    if not isinstance(secondary_layers, dict):
        raise TypeError("evaluate_nets takes its secondary layers as a dict of names to layers")
    program = compile_expression(expression)
    self._index_of(primary_layer, "evaluate_nets primary")
    for name, layer in secondary_layers.items():  # loop-ok: layers
        self._index_of(layer, f"evaluate_nets {name!r}")
    self._ensure_extracted()
    stream, net, written, skipped = self._native_program(program, primary_layer, secondary_layers, variables)
    has_skip = len(_kernel.port_p5_nonzero(skipped)) > 0
    if into is not None:
        if has_skip:
            raise NotImplementedError("evaluate_nets: a program that skips cannot be given an into= accumulator")
        # 1.2.0's `_same_rings` (_command_bodies/connectivity.py:2034-2047 at 7e98fa4d): vertex for
        # vertex, on the rows the accumulator holds. An earlier answer here is hollow -- its rows are
        # its region's ring stream (`_cpp_rings`, the very stream it would be materialised from) --
        # so they are read there, not by building the whole layer (`_polygon_layer` / `_owner_over`)
        # once per evaluation (MATERIALISED_ACCUMULATORS counts the reads that still build it).
        if isinstance(into, CppLayer) and into._cpp_hollow():
            held = into._cpp_rings()
        else:
            MATERIALISED_ACCUMULATORS["reads"] += 1
            held = into._host_row_vertices()[:3]
        if not _kernel.port_p5_same_rings(held, stream):
            raise ValueError("evaluate_nets into=: an accumulator must be an earlier answer over the SAME primary")
    out = CppLayer.born("polygon", primary_layer, _kernel.Region.from_rings(_key(primary_layer), *stream, merge=False))
    out._net, out._net_frame = interface_view(net), self._net_frame
    out._props = self._native_written(written, len(net), into)
    cpproute.count_route("evaluate_nets")
    return out.select(_kernel.port_p5_keep_rows(skipped)) if has_skip else out


METHODS = {"_native_totals": _native_totals, "_native_primary": _native_primary, "_native_written": _native_written,
           "_native_program": _native_program, "evaluate_nets": _kernel._session_command(evaluate_nets)}


# ----------------------------------------------------- the comparison

RATIO = "put('r', area(m) / area)"
SKIP = "var r = area(m) / area; put('ar', r); skip(r < 40.0)"


def evaluations(root, container):
    """A deck's chain of net programs, and their refusals, on stage 1 of a fresh read of the case."""
    found = ca.receivers(ORACLE, ca.opened(ORACLE, str(root), container))
    conn, g, m1, d1 = found["stacks"][1], found["g"], found["m1"], found["d1"]
    kept = {}

    def ratio():
        kept["ratio"] = conn.evaluate_nets(primary_layer=g, secondary_layers={"m": m1}, expression=RATIO)
        return kept["ratio"]

    def run(expression, primary=g, secondary=None, **options):
        return lambda: conn.evaluate_nets(primary_layer=primary, secondary_layers=secondary or {"m": m1},
                                          expression=expression, **options)
    calls = {"ratio": ratio,
             "diode into": lambda: conn.evaluate_nets(
                 primary_layer=g, secondary_layers={"d": d1}, expression="put('has_diode', area(d) > 0.16 ? 1 : 0)",
                 into=kept["ratio"]),
             "perimeter": run("put('pm', perimeter(m)); put('pg', perimeter)"),
             "skip": run(SKIP),
             "variables": run("put('k', area(m) * scale)", variables={"scale": 2}),
             "skip into": lambda: run(SKIP, into=kept["ratio"])(),
             "other primary into": lambda: run("put('x', area(d))", primary=m1, secondary={"d": d1},
                                               into=kept["ratio"])(),
             "secondary list": run(RATIO, secondary=[m1]),
             "syntax error": run("put('r', area(m) /"),
             "unknown name": run("put('r', area(q))"),
             "divide by zero": run("put('r', area(m) / 0)")}
    return {name: scenes.outcome(call) for name, call in calls.items()}  # loop-ok: the calls


@pytest.mark.parametrize("ratio", [0.0, 0.99], ids=["flat", "deep"])
@pytest.mark.parametrize("container", ca.CONTAINERS)
def test_evaluate_nets_answers_as_the_reference(tmp_path, monkeypatch, container, ratio):
    monkeypatch.setattr(settings, "flat_ratio_force_flattening", ratio)
    with monkeypatch.context() as patch:
        counts = scenes.spy(patch, Connectivity, ("_native_program",))
        mine = evaluations(tmp_path / "mine", container)
    with monkeypatch.context() as patch:
        for name, body in METHODS.items():  # loop-ok: five bodies
            patch.setattr(Connectivity, name, body)
        ran = scenes.spy(patch, Connectivity, tuple(METHODS))
        theirs = evaluations(tmp_path / "theirs", container)
    assert mine == theirs
    for name in ("ratio", "diode into", "perimeter", "skip"):  # loop-ok: the answers
        assert mine[name][0] in ("polygon", "polygon_ref"), (name, mine[name])
    assert mine["skip into"] == ("raised", "NotImplementedError",
                                 "evaluate_nets: a program that skips cannot be given an into= accumulator")
    assert mine["secondary list"] == ("raised", "TypeError",
                                      "evaluate_nets takes its secondary layers as a dict of names to layers")
    for name in ("other primary into", "syntax error", "unknown name"):  # loop-ok: refusals
        assert mine[name][0] == "raised", (name, mine[name])
    assert counts["_native_program answered"] >= 4, counts
    assert all(ran[name] >= 1 for name in METHODS), ran  # loop-ok: five bodies
