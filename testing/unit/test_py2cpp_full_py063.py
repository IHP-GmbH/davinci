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
"""The parted union's layer object (settle, handles, forget, area, the empty subtraction) and ``Mixin.join``.

The oracle is ``BaseParted``, the 67173255 bodies of ``PartedUnion`` copied into a layer class of their own, and
``ref_join``, the 67173255 ``Mixin.join``. Each scenario runs on the live layer and on the oracle built over the
same operands and parts; the observations and the sequence of native calls it made must be equal.
"""

import functools

import numpy as np
import pytest

import klayout.db as kdb

import davinci
from davinci import _cppcmds, _cppparted, _kernel, _port_p2_cmds, cpproute
from davinci.cpproute import CppLayer
from davinci.settings import settings

pytestmark = pytest.mark.host

_HANDLE_SLOT = CppLayer.__dict__["_handle"]
_MHANDLE_SLOT = CppLayer.__dict__["_mhandle"]


class BaseParted(CppLayer):
    """The 67173255 ``PartedUnion`` bodies."""

    __slots__ = ("_pops", "_pparts", "_pflat")

    @classmethod
    def over(cls, like, operands, parts, flat=False):
        """A parted union (base body)."""
        obj = cls.born("polygon", like, None, None)
        for slot, value in (("_pops", operands), ("_pparts", parts), ("_pflat", flat)):
            object.__setattr__(obj, slot, value)
        return obj

    @property
    def _handle(self):
        """The union's rows (base body)."""
        self._parted_settle()
        return _HANDLE_SLOT.__get__(self, CppLayer)

    @_handle.setter
    def _handle(self, value):
        _HANDLE_SLOT.__set__(self, value)

    @property
    def _mhandle(self):
        """The union's merged view (base body)."""
        self._parted_settle()
        return _MHANDLE_SLOT.__get__(self, CppLayer)

    @_mhandle.setter
    def _mhandle(self, value):
        _MHANDLE_SLOT.__set__(self, value)

    def _parted_settle(self):
        """Settle (base body)."""
        operands = object.__getattribute__(self, "_pops")
        if operands is None:
            return
        flat = object.__getattribute__(self, "_pflat")
        for slot in ("_pops", "_pparts", "_pflat"):
            object.__setattr__(self, slot, None)
        from davinci._cppcmds import _boolean_of, _stitchable

        pieces, merged = _boolean_of(*operands, "or")
        if flat:
            pieces, merged = (pieces if merged is None else merged), None
        _HANDLE_SLOT.__set__(self, _stitchable("__or__", pieces))
        _MHANDLE_SLOT.__set__(self, merged)

    def _cpp_hollow(self):
        """Hollow (base body)."""
        if object.__getattribute__(self, "_pops") is not None:
            return True
        return CppLayer._cpp_hollow(self)

    def _invalidate(self):
        """Forget (base body)."""
        for slot in ("_pops", "_pparts", "_pflat"):
            object.__setattr__(self, slot, None)
        CppLayer._invalidate(self)

    def area(self, *bounds):
        """The area (base body)."""
        from davinci import _cppcmds

        parts = object.__getattribute__(self, "_pparts")
        if parts is None or bounds or not _cppcmds._AREA_FROM_REGION:
            return CppLayer.area(self, *bounds)
        total = parts.exact_area()
        if total is None:
            return CppLayer.area(self)
        from davinci.cpproute import count_route
        from davinci.results import ScaledInteger

        count_route("area")
        return ScaledInteger(total, 2, self._dbu())

    def _cpp_boolean(self, other, name):
        """The empty subtraction (base body)."""
        from davinci._cppops import _BOOLEANS, _kind, _raw
        from davinci.cpproute import count_route, region_of

        parts = object.__getattribute__(self, "_pparts")
        if parts is not None and _BOOLEANS[name] == "not" and _kind(other) == "polygon" \
                and not _raw(other):
            try:
                theirs = region_of(other)
            except NotImplementedError:
                theirs = None
            if theirs is not None and theirs.is_empty():
                count_route(name)
                return _cppparted.PartedUnion.over(self, object.__getattribute__(self, "_pops"), parts, flat=True)
        return CppLayer._cpp_boolean(self, other, name)


def ref_join(self, other):
    """The 67173255 ``Mixin.join`` body."""
    from davinci._cppops import _kind
    from davinci.cpproute import CppLayer, count_route

    kind = _kind(self)
    self._same_kind(other, "join")
    other._check()
    shared = _port_p2_cmds._shared_join(self, other)
    if shared is not None:
        count_route("join")
        return shared
    right = CppLayer.adopt(other)
    if kind == "polygon":
        out = _port_p2_cmds._polygon_join(self, other)
    elif kind == "edge":
        out = _port_p2_cmds._edge_join(self, right)
    elif kind == "edge_pair":
        out = _port_p2_cmds._pair_join(self, right)
    else:
        raise TypeError("join requires polygon, edge or edge-pair layers")
    out._raw = self._raw
    return out


#: The oracle behind the same route wrapper the module puts on every command (the wrapper checks the receiver first).
REF_ROUTED_JOIN = _port_p2_cmds._route("join", ref_join)


def write_layout(path):
    """Drawn rows in a cell placed twice (8/0), fill squares at top (8/22), a slit (8/24), an empty 8/99."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    drw, fil, slt = layout.layer(8, 0), layout.layer(8, 22), layout.layer(8, 24)
    layout.layer(8, 99)
    top, cell = layout.create_cell("TOP"), layout.create_cell("ROWS")
    frame = kdb.Polygon(kdb.Box(0, 0, 3000, 3000))
    frame.insert_hole(kdb.Box(400, 400, 2600, 2600))
    cell.shapes(drw).insert(frame)
    for k in range(60):
        cell.shapes(drw).insert(kdb.Box(4000 + 300 * (k % 10), 200 + 300 * (k // 10),
                                        4150 + 300 * (k % 10), 330 + 300 * (k // 10)))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, False, 0, 0)))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, True, 0, 9000)))
    for k in range(80):
        x, y = 200 + 250 * (k % 40), 3800 + 300 * (k // 40)
        top.shapes(fil).insert(kdb.Box(x, y, x + 100, y + 100))
    top.shapes(fil).insert(kdb.Box(4150, 200, 4250, 330))
    top.shapes(fil).insert(kdb.Box(4900, 230, 5000, 300))
    top.shapes(fil).insert(kdb.Box(1000, 1000, 1500, 1500))
    top.shapes(slt).insert(kdb.Box(4020, 220, 4060, 260))
    layout.write(str(path))


class Env:
    """The layers of the fixture layout and the recorded native calls."""

    def __init__(self, layout, events):
        self.drw, self.fil, self.empty, self.slit = (layout.read_layer(8, d) for d in (0, 22, 99, 24))
        self.events = events

    @functools.cached_property
    def fill_edges(self):
        """The fill layer as an edge LAYER (``to_edges()``), made once, outside any recorded window."""
        return self.fil.to_edges()

    @functools.cached_property
    def drawn_edges(self):
        """The drawn layer as an edge layer, made once."""
        return self.drw.to_edges()

    def pair(self, flat=False):
        """The live parted union and the oracle over the same operands and parts."""
        union = self.drw | self.fil
        assert type(union) is _cppparted.PartedUnion
        ops, parts = union._pops, union._pparts
        assert ops is not None and parts is not None
        if flat:
            union = _cppparted.PartedUnion.over(self.drw, ops, parts, flat=True)
        return union, BaseParted.over(self.drw, ops, parts, flat=flat), ops, parts

    def run(self, layer, scenario):
        """What the scenario observes on the layer, and the native calls it made."""
        del self.events[:]
        observed = scenario(layer)
        return observed, tuple(self.events)


@pytest.fixture(name="env")
def _env(monkeypatch, tmp_path):
    before = settings.mode, settings.device, settings.threads
    settings.mode, settings.device, settings.threads = "deep", "cpu", 1
    monkeypatch.setattr(_cppparted, "_PARTED_MIN", 0)
    monkeypatch.setattr(_cppparted, "_ONLY_WHEN_MEMORY_BINDS", False)
    events = []
    real_boolean = _kernel._operand_boolean_of
    real_stitch = _cppcmds._stitchable
    real_count = cpproute.count_route

    def boolean(mine, theirs, op):
        events.append(("native_boolean", op, type(mine).__name__, type(theirs).__name__))
        return real_boolean(mine, theirs, op)

    def stitch(name, handle):
        events.append(("stitch", name))
        return real_stitch(name, handle)

    def count(name):
        events.append(("count", name))
        return real_count(name)

    monkeypatch.setattr(_kernel, "_operand_boolean_of", boolean)
    monkeypatch.setattr(_cppcmds, "_stitchable", stitch)
    monkeypatch.setattr(cpproute, "count_route", count)
    gds = tmp_path / "parted.gds"
    write_layout(gds)
    yield Env(davinci.Layout(str(gds)), events)
    settings.mode, settings.device, settings.threads = before


def shape(handle):
    """A region's geometry as plain values (None for none)."""
    if handle is None:
        return None
    x, y, sizes = handle.hull_and_hole_rings()
    return (handle.count(), handle.exact_area(), handle.bbox(),
            tuple(np.asarray(x).tolist()), tuple(np.asarray(y).tolist()), tuple(np.asarray(sizes).tolist()))


def outcome(fn):
    """The value of a call, or the class and text of what it raised."""
    try:
        return "value", fn()
    except Exception as error:  # the comparison is of the class and the text
        return type(error), str(error)


def state(layer):
    """The three parted slots, as plain values."""
    return (object.__getattribute__(layer, "_pops") is not None,
            object.__getattribute__(layer, "_pparts") is not None,
            object.__getattribute__(layer, "_pflat"))


def handle_first(layer):
    """Rows, then merged view, then the slots and hollowness."""
    first = shape(layer._handle)
    return first, shape(layer._mhandle), state(layer), layer._cpp_hollow()


def mhandle_first(layer):
    """Merged view, then rows."""
    first = shape(layer._mhandle)
    return first, shape(layer._handle), state(layer)


def hollow_then_settle(layer):
    """Hollow while parted, settled once however often it is asked."""
    before = layer._cpp_hollow(), state(layer)
    layer._parted_settle()
    layer._parted_settle()
    return before, state(layer), shape(layer._handle)


def forget_unsettled(layer):
    """Forget drops the parts and computes nothing."""
    layer._invalidate()
    return state(layer), outcome(layer._cpp_hollow)


def forget_settled(layer):
    """Forget after the rows were read."""
    shape(layer._handle)
    layer._invalidate()
    return state(layer), outcome(layer._cpp_hollow)


def set_handle(layer):
    """Setting a handle does not settle the union."""
    layer._handle = None
    layer._mhandle = None
    return state(layer), layer._cpp_hollow()


def area_parts(layer):
    """The area comes from the parts: nothing is settled."""
    answer = layer.area()
    return answer.value, type(answer).__name__, state(layer)


def area_bounds(layer):
    """An area with bounds settles and the route answers."""
    got = outcome(lambda: layer.area(0, 10 ** 9).value)
    return got, state(layer)


SCENARIOS = [handle_first, mhandle_first, hollow_then_settle, forget_unsettled, forget_settled, set_handle,
             area_parts, area_bounds]


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda fn: fn.__name__)
def test_the_layer_is_the_base_layer(env, scenario, flat):
    """Every scenario: the same observations and the same native calls as the 67173255 bodies."""
    live, ref, _, _ = env.pair(flat)
    got = env.run(live, scenario)
    want = env.run(ref, scenario)
    assert got == want


def test_a_settle_runs_the_native_boolean_once(env):
    """Two reads of a parted layer make ONE native union of its operands, then the stitch check."""
    live, _, _, _ = env.pair()
    env.run(live, handle_first)
    calls = [e for e in env.events if e[0] != "count"]
    assert calls == [("native_boolean", "or", "Region", "Region"), ("stitch", "__or__")]
    assert state(live) == (False, False, None)


def test_the_flat_layer_reads_the_merged_view(env):
    """A flat parted layer holds the merged view as its rows and no separate view."""
    live, _, ops, _ = env.pair(flat=True)
    pieces, merged = _cppcmds._boolean_of(*ops, "or")
    want = shape(pieces if merged is None else merged)
    assert shape(live._handle) == want
    assert live._mhandle is None


def test_the_area_does_not_settle(env):
    """The parted area reads the parts: no native boolean runs."""
    live, _, _, _ = env.pair()
    env.run(live, area_parts)
    assert [e for e in env.events if e[0] == "native_boolean"] == []
    assert ("count", "area") in env.events
    assert state(live)[0] is True


def test_the_area_with_the_route_switch_off(env, monkeypatch):
    """With the region area switched off the route answers, after a settle."""
    monkeypatch.setattr(_cppcmds, "_AREA_FROM_REGION", False)
    live, ref, _, _ = env.pair()
    assert env.run(live, area_parts) == env.run(ref, area_parts)


class NoArea:
    """Parts that cannot say their area."""

    def exact_area(self):
        """No answer."""
        return None


def test_parts_that_cannot_say_their_area(env):
    """exact_area None falls to the route's answer on the settled union."""
    _, _, ops, _ = env.pair()
    live = _cppparted.PartedUnion.over(env.drw, ops, NoArea())
    ref = BaseParted.over(env.drw, ops, NoArea())
    assert env.run(live, area_parts) == env.run(ref, area_parts)


def test_a_failed_stitch_leaves_the_parts_dropped(env, monkeypatch):
    """A refused stitch raises once; the parts stay dropped, as in the base."""
    def refuse(name, handle):
        env.events.append(("stitch", name))
        raise NotImplementedError("stranded hole")

    monkeypatch.setattr(_cppcmds, "_stitchable", refuse)
    live, ref, _, _ = env.pair()

    def scenario(layer):
        return outcome(lambda: layer._handle), state(layer), outcome(lambda: layer._handle)

    assert env.run(live, scenario) == env.run(ref, scenario)


OTHERS = ["empty", "slit", "fill", "edges", "text", "none"]


def pick(env, which):
    """The second operand of a boolean."""
    return {"empty": lambda: env.empty, "slit": lambda: env.slit, "fill": lambda: env.fil,
            "edges": lambda: env.fill_edges, "text": lambda: "x", "none": lambda: None}[which]()


def boolean_with(name, other, ops):
    """A scenario: ``layer._cpp_boolean(other, name)`` and what the answer is."""
    def scenario(layer):
        answer = outcome(lambda: layer._cpp_boolean(other, name))
        if answer[0] != "value":
            return answer
        got = answer[1]
        parted = isinstance(got, _cppparted.PartedUnion)
        flags = (state(got), object.__getattribute__(got, "_pops") is ops) if parted else None
        return type(got).__name__, parted, flags, outcome(lambda: shape(cpproute.region_of(got)))
    return scenario


@pytest.mark.parametrize("which", OTHERS)
@pytest.mark.parametrize("name", ["__sub__", "not_", "and_", "__or__", "xor", "__xor__", "__and__"])
def test_the_empty_subtraction_stays_parted(env, name, which):
    """Only polygon minus an empty polygon layer is the parted union again; the rest settles first."""
    other = pick(env, which)  # made before any recorded run, so both runs see the same operand
    live, ref, ops, _ = env.pair()
    scenario = boolean_with(name, other, ops)
    got = env.run(live, scenario)
    assert got == env.run(ref, scenario)
    if which in ("empty", "slit", "fill"):
        assert isinstance(got[0][0], str), got[0]  # a layer answer, not a refusal


def test_the_empty_subtraction_is_flat_and_counted(env):
    """The kept layer shares the operands, is flat and counts the command; nothing settles."""
    live, _, ops, parts = env.pair()
    del env.events[:]
    out = live._cpp_boolean(env.empty, "__sub__")
    assert type(out) is _cppparted.PartedUnion
    assert object.__getattribute__(out, "_pops") is ops
    assert object.__getattribute__(out, "_pparts") is parts
    assert object.__getattribute__(out, "_pflat") is True
    assert env.events == [("count", "__sub__")]


def test_a_missing_region_falls_to_the_route(env, monkeypatch):
    """A polygon layer that cannot be bridged is not an empty subtrahend."""
    def refuse(layer):
        raise NotImplementedError("not bridgeable")

    live, ref, ops, _ = env.pair()
    monkeypatch.setattr(cpproute, "region_of", refuse)
    scenario = boolean_with("__sub__", env.empty, ops)
    assert env.run(live, scenario) == env.run(ref, scenario)


def join_view(out):
    """A join's answer as plain values."""
    if out is None:
        return None
    region = None
    if out._lay_type.startswith("polygon"):
        region = outcome(lambda: shape(cpproute.region_of(out)))
    return type(out).__name__, out._lay_type, int(out.size), out._raw, region


def join_answer(fn, env, left, right):
    """A join's outcome (value viewed, or error) and the native calls it made."""
    del env.events[:]
    got = outcome(lambda: join_view(fn(left, right)))
    return got, tuple(env.events)


JOINS = {
    "polygons": lambda e: (e.drw, e.fil),
    "polygon_empty": lambda e: (e.drw, e.empty),
    "empty_polygon": lambda e: (e.empty, e.slit),
    "self": lambda e: (e.fil, e.fil),
    "edges": lambda e: (CppLayer.adopt(e.fill_edges), e.drawn_edges),
    "kinds": lambda e: (e.drw, e.fill_edges),
    "not_a_layer": lambda e: (e.drw, "x"),
    "none": lambda e: (e.drw, None),
    "parted_left": lambda e: (e.drw | e.fil, e.slit),
    "parted_right": lambda e: (e.slit, e.drw | e.fil),
}


@pytest.mark.parametrize("case", sorted(JOINS))
def test_join_is_the_base_join(env, case):
    """The join of every shape of operand: the same answer, error and native calls as the 67173255 body."""
    got = join_answer(_port_p2_cmds.Mixin.join, env, *JOINS[case](env))
    want = join_answer(REF_ROUTED_JOIN, env, *JOINS[case](env))
    assert got == want
    if case in ("polygons", "polygon_empty", "empty_polygon", "self", "edges"):
        assert got[0][0] == "value", got[0]  # a joined layer, not a refusal


def test_a_public_edge_join_returns_a_layer(env):
    """``edge_layer.join(other)`` reaches the route through the dispatcher's ``CppLayer.adopt`` (cpproute.py:1180)."""
    joined = env.fill_edges.join(env.drawn_edges)
    assert join_view(joined)[:2] == (type(joined).__name__, joined._lay_type)
    assert joined._lay_type.startswith("edge")
    assert int(joined.size) == int(env.fill_edges.size) + int(env.drawn_edges.size)


def test_join_orders_its_refusals(env):
    """A kind mismatch and a non-layer are refused with the base's class and text."""
    for left, right in ((env.drw, env.fill_edges), (env.drw, "x")):
        got = outcome(lambda: _port_p2_cmds.Mixin.join(left, right))
        want = outcome(lambda: REF_ROUTED_JOIN(left, right))
        assert got[0] is TypeError and got == want
