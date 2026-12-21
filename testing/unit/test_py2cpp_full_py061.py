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
"""The two-operand boolean's gates and split, and the merged deep union's owner columns."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cppcmds as cmds, _cppresolve, _kernel, _native_builders, flatness, placement
from davinci import _runcontext
from davinci import _cppbent
from davinci.arrays.polygon import PolygonArray
from davinci.cpproute import _key
from davinci.layer import Layer
from davinci.settings import settings
from test_py2cpp_full_py030 import box, columns

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def region(rings, merge=True):
    return _kernel.Region.from_rings(1, *columns(rings, np.int64), merge=merge)


def bars():
    return [[(0, 0), (0, 2), (12, 2), (12, 0)], [(0, 10), (0, 12), (12, 12), (12, 10)],
            [(0, 0), (0, 12), (2, 12), (2, 0)], [(10, 0), (10, 12), (12, 12), (12, 0)]]


SHAPES = {
    "empty": ([], True),
    "box": ([box(0)], True),
    "overlap": ([box(3)], True),
    "abut": ([box(5)], True),
    "corner": ([box(5, 5)], True),
    "donut": (bars(), True),
    "inside_donut": ([box(4, 4, 2)], True),
    "sloped": ([[(0, 0), (10, 0), (0, 10)]], True),
    "raw_twins": ([box(0), box(0), box(3)], False),
    "far": ([box(1000)], True),
}


def ref_boolean_of(mine, theirs, op):
    """The 67173255 ``_boolean_of`` body."""
    if mine.is_empty():
        return (mine if op in ("and", "not") else theirs), None
    if theirs.is_empty():
        return (theirs if op == "and" else mine), None
    return mine.boolean_split(theirs, op)


def outcome(fn, *args):
    try:
        return "value", fn(*args)
    except Exception as error:  # the comparison is of the class and the text
        return type(error), str(error)


def geometry(handle):
    x, y, sizes = handle.hull_and_hole_rings()
    return handle.count(), handle.exact_area(), handle.bbox(), np.asarray(x), np.asarray(y), np.asarray(sizes)


def same_geometry(got, want):
    assert got[:3] == want[:3]
    for left, right in zip(got[3:], want[3:], strict=True):
        np.testing.assert_array_equal(left, right, strict=True)


def same_answer(got, want, operands):
    assert got[0] == want[0]
    if got[0] != "value":
        assert got[1] == want[1]
        return
    (pieces, merged), (ref_pieces, ref_merged) = got[1], want[1]
    for index, operand in enumerate(operands):
        # an operand answered as itself is the same object on both sides
        assert (pieces is operand) == (ref_pieces is operand), index
    assert (merged is None) == (ref_merged is None)
    if not any(pieces is operand for operand in operands):
        same_geometry(geometry(pieces), geometry(ref_pieces))
    if merged is not None:
        same_geometry(geometry(merged), geometry(ref_merged))


@pytest.mark.parametrize("op", ["and", "not", "or", "xor", "nand", "AND", ""])
@pytest.mark.parametrize("pair", list(itertools.product(SHAPES, repeat=2)))
def test_regions_answer_as_the_stored_body(pair, op):
    mine, theirs = (region(*SHAPES[name]) for name in pair)
    same_answer(outcome(cmds._boolean_of, mine, theirs, op), outcome(ref_boolean_of, mine, theirs, op), (mine, theirs))


@pytest.mark.parametrize("op", ["and", "not", "or", "xor"])
def test_an_empty_operand_is_answered_as_itself_or_the_other(op):
    empty, full = region([]), region([box(0)])
    assert cmds._boolean_of(empty, full, op) == ((empty if op in ("and", "not") else full), None)
    assert cmds._boolean_of(full, empty, op) == ((empty if op == "and" else full), None)
    assert cmds._boolean_of(empty, empty, op) == ((empty if op in ("and", "not") else empty), None)


def test_the_gates_come_before_the_unknown_word():
    empty, full, other = region([]), region([box(0)]), region([box(3)])
    assert cmds._boolean_of(empty, full, "nand") == (full, None)
    assert cmds._boolean_of(full, empty, "nand") == (full, None)
    with pytest.raises(ValueError, match="^unknown boolean 'nand'$"):
        cmds._boolean_of(full, other, "nand")


class Duck:
    """A stand-in with the operand methods only, as the older tests pass."""

    def __init__(self, empty, log, name):
        self.empty, self.log, self.name = empty, log, name

    def is_empty(self):
        self.log.append(("empty", self.name))
        return self.empty

    def boolean_split(self, other, op):
        self.log.append(("split", self.name, other.name, op))
        return ("pieces", self.name), ("merged", op)


@pytest.mark.parametrize("op", ["and", "not", "or", "xor", "nand", None, 3])
@pytest.mark.parametrize("empties", list(itertools.product([False, True], repeat=2)))
def test_other_operands_use_their_own_methods_in_the_stored_order(empties, op):
    log = []
    mine, theirs = Duck(empties[0], log, "a"), Duck(empties[1], log, "b")
    got = outcome(cmds._boolean_of, mine, theirs, op)
    asked = list(log)
    log.clear()
    want = outcome(ref_boolean_of, mine, theirs, op)
    assert got == want and asked == log


@pytest.mark.parametrize("bad", [None, 7, "x", Duck(False, [], "d")])
@pytest.mark.parametrize("op", ["and", "or", None])
def test_a_second_operand_of_the_wrong_kind_fails_as_before(bad, op):
    full, empty = region([box(0)]), region([])
    for mine, theirs in ((full, bad), (empty, bad), (bad, full)):
        assert outcome(cmds._boolean_of, mine, theirs, op) == outcome(ref_boolean_of, mine, theirs, op)


def test_an_operand_not_a_text_word_reaches_the_regions_own_check():
    full, other = region([box(0)]), region([box(3)])
    got = outcome(cmds._boolean_of, full, other, b"and")
    assert got == outcome(ref_boolean_of, full, other, b"and")
    assert got[0] is TypeError


def test_an_uncaught_error_from_a_stand_in_propagates():
    class Boom(Duck):
        def is_empty(self):
            raise RuntimeError("boom")

    log = []
    for fn in (cmds._boolean_of, ref_boolean_of):
        with pytest.raises(RuntimeError, match="^boom$"):
            fn(Boom(False, log, "a"), Duck(False, log, "b"), "and")


# The owner columns the merged deep union builds.

LIMITS = [0, 1, -1, 5, 2**31 - 1, 2**31, 2**32 - 1, 2**32, 2**32 + 5, -2**31, 2**40 + 3]


INSIDE = [v for v in LIMITS if 0 <= v <= 2**32 - 1]
OUTSIDE = [v for v in LIMITS if not 0 <= v <= 2**32 - 1]


@pytest.mark.parametrize("variant_dtype", [np.int32, np.int64, np.uint32])
@pytest.mark.parametrize("size_dtype", [np.int32, np.int64, np.uint32])
def test_owner_columns_cast_like_the_unsigned_cast(variant_dtype, size_dtype):
    info_v, info_s = np.iinfo(variant_dtype), np.iinfo(size_dtype)
    ctid = np.array([v for v in INSIDE if info_v.min <= v <= info_v.max], dtype=variant_dtype)
    sizes = np.array([s for s in INSIDE[::-1] if info_s.min <= s <= info_s.max][:len(ctid)], dtype=size_dtype)
    ctid = ctid[:len(sizes)]
    variants, counts = _kernel.generate_owner_columns(sizes, ctid)
    np.testing.assert_array_equal(np.asarray(variants), ctid.astype(np.uint32), strict=True)
    np.testing.assert_array_equal(np.asarray(counts), sizes.astype(np.uint32), strict=True)


@pytest.mark.parametrize("value, dtype", [(v, np.int64) for v in OUTSIDE] + [(-1, np.int32), (-2**31, np.int32)])
def test_owner_columns_refuse_what_the_unsigned_cast_wrapped(value, dtype):
    outside, fits = np.array([5, value], dtype=dtype), np.array([5, 6], dtype=np.uint32)
    with pytest.raises(OverflowError, match="^variants holds a value outside uint32$"):
        _kernel.generate_owner_columns(fits, outside)
    with pytest.raises(OverflowError, match="^sizes holds a value outside uint32$"):
        _kernel.generate_owner_columns(outside, fits)


# ``_host_deep_merged``, every refusal in the stored order, then the answer it builds.

CORE = object()
OTHER = object()
FAULTS = ["device", "no_core", "other_layout", "no_walk", "no_deep", "bent", "no_rows", "width", "sloped",
          "unresolved", "unmerged"]


def ref_host_deep_merged(layers, rectilinear):
    """The head body of ``_host_deep_merged`` before PY061, with the 67173255 unsigned casts of its owner columns inline."""
    from davinci._cppbent import host_merged_in_clusters
    from davinci._native_builders import host_attributed_rows, host_deep_generated
    from davinci._runcontext import device_word

    mine = layers[0]
    core = mine._layout
    if (device_word() != "cpu" or core is None
            or any(other._layout is not core for other in layers)
            or not placement.can_flatten_natively(core)
            or not any(flatness.prefers_deep(other) for other in layers)):
        return None
    plan = _cppresolve.operand_plan(*layers)
    if not plan.get("_regular", True):
        return None if len(layers) != 1 or rectilinear else host_merged_in_clusters(mine)
    rows = [host_attributed_rows(other, plan) for other in layers]
    if any(got is None for got in rows) or {got[0].dtype for got in rows} != {plan["s_dx"].dtype} \
            or (rectilinear and not all(cmds._host_rectilinear(*got[:3]) for got in rows)):
        return None
    x, y, sizes, ctid = (_kernel.p7_concat(cols).astype(cols[0].dtype, copy=False) for cols in zip(*rows))
    comb = Layer.from_vertices(mine.layer, mine.datatype, x, y, sizes, layout=core,
                               polygon_array=PolygonArray(ctid.astype(np.uint32), sizes.astype(np.uint32)))
    got = _cppresolve.resolved(comb, 0, owned=True)
    if got is None:
        return None
    rx, ry, rs, frame, _pid = got
    answer, out_frame, _why = _kernel.sized_per_frame(_key(mine), rx, ry, rs, frame, 0, 0, 0, owned=True)
    if answer is None:
        return None
    return host_deep_generated(mine, plan, answer, out_frame)


def stand_layer(layout):
    return SimpleNamespace(_layout=layout, layer=3, datatype=1, _layer=3, _datatype=1)


def rows_of(sloped, width, past_uint32=False):
    x = np.array([0, 10, 10, 0, 20, 30, 30, 20], dtype=np.int32)
    y = np.array([0, 0, 10, 10, 0, 0, 7 if sloped else 10, 10], dtype=np.int32)
    sizes = np.array([4, 4], dtype=width)
    ctid = np.array([2, 2**32 + 3 if past_uint32 else 3], dtype=np.int64)
    return x, y, sizes, ctid


def install(monkeypatch, faults, calls):
    plan = {"_regular": "bent" not in faults, "s_dx": np.zeros(0, dtype=np.int32)}

    def record(name):
        def hook(*args, **kwargs):
            calls.append((name, args, kwargs))
        return hook

    def operand_plan(*layers):
        record("plan")(*layers)
        return plan

    def attributed(layer, given):
        record("rows")(layer, "plan")
        return None if "no_rows" in faults else rows_of("sloped" in faults, np.int64, "past_uint32" in faults)

    def from_vertices(cls, layer, datatype, x, y, sizes, polygon_array=None, layout=None, *, copy=False):
        record("from_vertices")(layer, datatype, np.asarray(x), np.asarray(y), np.asarray(sizes),
                                np.asarray(polygon_array.cell_trans_id), np.asarray(polygon_array.vertex_count),
                                layout)
        return SimpleNamespace(tag="combined")

    def resolved(layer, d, *, owned=False):
        record("resolved")(layer.tag, d, owned)
        return None if "unresolved" in faults else (np.arange(3), np.arange(3), np.array([3]), np.array([0]), None)

    def sized(key, rx, ry, rs, frame, *rest, owned=False):
        record("sized")(key, rx, ry, rs, frame, rest, owned)
        return (None if "unmerged" in faults else (np.arange(2), np.arange(2), np.array([2]))), np.array([1]), "why"

    def generated(layer, given, stream, frame):
        record("generated")(layer, "plan", stream, frame)
        return "answer"

    monkeypatch.setattr(_runcontext, "device_word", lambda: "cuda" if "device" in faults else "cpu")
    monkeypatch.setattr(placement, "can_flatten_natively", lambda core: "no_walk" not in faults)
    monkeypatch.setattr(flatness, "prefers_deep", lambda layer: "no_deep" not in faults)
    monkeypatch.setattr(_cppresolve, "operand_plan", operand_plan)
    monkeypatch.setattr(_cppresolve, "resolved", resolved)
    monkeypatch.setattr(_kernel, "sized_per_frame", sized)
    monkeypatch.setattr(_native_builders, "host_attributed_rows", attributed)
    monkeypatch.setattr(_native_builders, "host_deep_generated", generated)
    monkeypatch.setattr(_cppbent, "host_merged_in_clusters", lambda layer: calls.append(("clusters", (layer,), {})) or "bent")
    monkeypatch.setattr(Layer, "from_vertices", classmethod(from_vertices))
    return plan


def flatten(calls):
    out = []
    for name, args, kwargs in calls:
        flat = []
        for value in args:
            if isinstance(value, np.ndarray):
                flat.append((str(value.dtype), value.tolist()))
            elif isinstance(value, tuple):
                flat.append(tuple((str(v.dtype), v.tolist()) if isinstance(v, np.ndarray) else v for v in value))
            else:
                flat.append(value)
        out.append((name, flat, kwargs))
    return out


def run(fn, monkeypatch, faults, count, rectilinear):
    calls = []
    plan = install(monkeypatch, faults, calls)
    core = None if "no_core" in faults else CORE
    layers = [stand_layer(core)] + [stand_layer(OTHER if "other_layout" in faults else core)] * (count - 1)
    if "width" in faults:
        plan["s_dx"] = np.zeros(0, dtype=np.int64)
    got = outcome(fn, tuple(layers), rectilinear)
    return got, flatten(calls)


FAULT_SETS = [()] + [(f,) for f in FAULTS] + list(itertools.combinations(FAULTS, 2))


@pytest.mark.parametrize("rectilinear", [True, False])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("faults", FAULT_SETS, ids=lambda f: "+".join(f) or "none")
def test_the_merged_deep_answer_asks_and_builds_as_the_stored_body(faults, count, rectilinear, monkeypatch):
    # a second layout is only a fault when there is a second layer
    count = max(count, 2) if "other_layout" in faults else count
    got = run(cmds._host_deep_merged, monkeypatch, faults, count, rectilinear)
    want = run(ref_host_deep_merged, monkeypatch, faults, count, rectilinear)
    assert got == want
    names = [name for name, _args, _kw in got[1]]
    if not faults:
        assert got[0] == ("value", "answer")
        assert names == ["plan"] + ["rows"] * count + ["from_vertices", "resolved", "sized", "generated"]
    if faults == ("bent",) and count == 1 and not rectilinear:
        assert got[0] == ("value", "bent") and names == ["plan", "clusters"]
    if faults == ("bent",) and (count == 2 or rectilinear):
        assert got[0] == ("value", None) and names == ["plan"]


def test_the_combined_owner_holds_the_unsigned_columns(monkeypatch):
    got, calls = run(cmds._host_deep_merged, monkeypatch, (), 2, True)
    build = next(args for name, args, _kw in calls if name == "from_vertices")
    assert build[5] == ("uint32", [2, 3, 2, 3])
    assert build[6] == ("uint32", [4, 4, 4, 4])


def test_an_owner_past_uint32_is_refused_by_name(monkeypatch):
    # the stored body's astype wrapped 2**32 + 3 to 3; the native cast refuses it, naming the column
    want, _calls = run(ref_host_deep_merged, monkeypatch, ("past_uint32",), 2, True)
    assert want[0] == "value"
    got, calls = run(cmds._host_deep_merged, monkeypatch, ("past_uint32",), 2, True)
    assert got == (OverflowError, "variants holds a value outside uint32")
    assert "from_vertices" not in [name for name, _args, _kw in calls]
