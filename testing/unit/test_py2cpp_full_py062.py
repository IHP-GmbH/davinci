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
"""The union kept as parts: its gates, its intersection with the near polygons, and the join of two row regions."""

import itertools

import numpy as np
import pytest

from davinci import _cppparted, _kernel, cpproute
from davinci._cppcmds import _rows_joined
from davinci.settings import settings
from test_py2cpp_full_py030 import box, columns
from test_py2cpp_full_py061 import geometry, same_geometry

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def region(rings, merge=True):
    return _kernel.Region.from_rings(1, *columns(rings, np.int64), merge=merge)


def outcome(fn, *args):
    try:
        return "value", fn(*args)
    except Exception as error:  # the comparison is of the class and the text
        return type(error), str(error)


def ref_parted_union(layer, name, mine, theirs):
    """The 67173255 ``parted_union`` body."""
    from davinci.cpproute import count_route

    if _cppparted._PARTED_MIN is None or mine.is_empty() or theirs.is_empty():
        return None
    whole, other = (mine, theirs) if int(mine.count()) >= int(theirs.count()) else (theirs, mine)
    total = int(whole.count())
    if total < _cppparted._PARTED_MIN or not whole.is_rectilinear() or not other.is_rectilinear():
        return None
    if _cppparted._ONLY_WHEN_MEMORY_BINDS and _cppparted._union_fits(whole, other):
        return None
    rows = whole.rows_near(other)
    if int(rows.shape[0]) > total * _cppparted._NEAR_SHARE:
        return None
    near = whole.select(rows)
    del rows
    pieces, merged = other.boolean_split(near, "and")
    del near
    overlap = pieces if merged is None else merged
    del pieces, merged
    terms = [] if overlap.is_empty() else [(overlap, -1)]
    if not whole.exportable() or not other.exportable():
        return None
    count_route(name)
    return _cppparted.PartedUnion.over(layer, (mine, theirs), _cppparted._PartedRegion(whole, other, terms))


@pytest.fixture
def recorded(monkeypatch):
    """The route's count and the parted layer's constructor, recorded; ``_union_fits`` answers as told."""
    log = []
    state = {"fits": False}

    def fits(whole, other):
        log.append(("fits", whole, other))
        return state["fits"]

    monkeypatch.setattr(_cppparted, "_union_fits", fits)
    monkeypatch.setattr(cpproute, "count_route", lambda name: log.append(("count", name)))
    monkeypatch.setattr(_cppparted.PartedUnion, "over", classmethod(
        lambda cls, layer, operands, parts, flat=False: log.append(("over", layer, operands, parts)) or ("over", layer)))
    return log, state


def grid(count, side=10, pitch=20):
    return [box((i % 4) * pitch, (i // 4) * pitch, side) for i in range(count)]


def bars():
    return [[(0, 0), (0, 2), (12, 2), (12, 0)], [(0, 10), (0, 12), (12, 12), (12, 10)],
            [(0, 0), (0, 12), (2, 12), (2, 0)], [(10, 0), (10, 12), (12, 12), (12, 0)]]


CASES = {
    "one_near": (grid(16), [box(5, 5, 10)]),
    "far": (grid(16), [box(1000)]),
    "half_near": (grid(16), [box(5 + 40 * (i % 2), 5 + 20 * i, 10) for i in range(8)]),
    "all_near": (grid(16), [box(i * 20 % 80 + 2, i // 4 * 20 + 2, 4) for i in range(16)]),
    "inside": (grid(16), [box(2, 2, 3)]),
    "ring_and_box": (bars() + grid(8), [box(4, 4, 6)]),
    "sloped": (grid(16), [[(0, 0), (10, 0), (0, 10)]]),
    "sloped_whole": (grid(16) + [[(500, 0), (510, 0), (500, 10)]], [box(5, 5, 10)]),
    "tie": (grid(2), [box(5, 5, 10), box(60, 60, 4)]),
    "abut": (grid(16), [box(10, 0, 10)]),
    "empty": (grid(4), []),
}
SHARES = [0.25, 0.0, 1.0, 1, 0.5, float("inf"), np.float64(0.25), np.float64(1.0)]
MINS = [None, 0, 1, 16, 17, 10**30]


def operand_regions(case, swap):
    first, second = (region(rings) for rings in CASES[case])
    return (second, first) if swap else (first, second)


def summarise(answer, log, operands):
    """The calls of one run with every region replaced by its place or geometry."""
    index = {id(operand): place for place, operand in enumerate(operands)}
    out = []
    for entry in log:
        if entry[0] == "fits":
            out.append(("fits", index[id(entry[1])], index[id(entry[2])]))
        elif entry[0] == "over":
            parts = entry[3]
            out.append(("over", entry[1], tuple(index[id(o)] for o in entry[2]), index[id(parts.whole)],
                        index[id(parts.other)], [(geometry(r), sign) for r, sign in parts.terms]))
        else:
            out.append(entry)
    return answer, out


def same_run(got, want):
    assert got[0] == want[0]
    assert len(got[1]) == len(want[1])
    for left, right in zip(got[1], want[1]):
        if left[0] == "over":
            assert left[:5] == right[:5]
            assert len(left[5]) == len(right[5])
            for (lgeo, lsign), (rgeo, rsign) in zip(left[5], right[5]):
                assert lsign == rsign
                same_geometry(lgeo, rgeo)
        else:
            assert left == right


@pytest.mark.parametrize("fits", [False, True])
@pytest.mark.parametrize("binds", [True, False])
@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("least", MINS)
@pytest.mark.parametrize("share", SHARES)
def test_the_parted_union_answers_as_the_stored_body(case, swap, least, share, binds, fits, recorded, monkeypatch):
    log, state = recorded
    state["fits"] = fits
    monkeypatch.setattr(_cppparted, "_PARTED_MIN", least)
    monkeypatch.setattr(_cppparted, "_NEAR_SHARE", share)
    monkeypatch.setattr(_cppparted, "_ONLY_WHEN_MEMORY_BINDS", binds)
    mine, theirs = operand_regions(case, swap)
    runs = []
    for fn in (_cppparted.parted_union, ref_parted_union):
        log.clear()
        answer = outcome(fn, "layer", "or", mine, theirs)
        runs.append(summarise(answer, list(log), (mine, theirs)))
    same_run(*runs)


def test_a_union_past_every_gate_is_kept_as_parts(recorded, monkeypatch):
    log, state = recorded
    monkeypatch.setattr(_cppparted, "_PARTED_MIN", 0)
    mine, theirs = operand_regions("one_near", False)
    assert _cppparted.parted_union("layer", "or", mine, theirs) == ("over", "layer")
    kinds = [entry[0] for entry in log]
    assert kinds == ["fits", "count", "over"]
    parts = log[2][3]
    assert parts.whole is mine and parts.other is theirs and [sign for _r, sign in parts.terms] == [-1]


@pytest.mark.parametrize("share", [float("inf"), np.float64(0.25), np.float64(1.0)])
def test_the_native_gate_feeds_the_fallback_overlap(share, recorded, monkeypatch):
    # two regions and an int floor take the native gate; a share that is no plain int or float takes the stored
    # method calls for the overlap, which need the gate's polygon count
    log, _state = recorded
    monkeypatch.setattr(_cppparted, "_PARTED_MIN", 0)
    monkeypatch.setattr(_cppparted, "_NEAR_SHARE", share)
    mine, theirs = operand_regions("one_near", False)
    picked = _kernel._operand_parted_gate(mine, theirs, 0)
    assert picked[:2] == (mine, theirs) and picked[2] == 16 and type(picked[2]) is int
    assert _cppparted.parted_union("layer", "or", mine, theirs) == ("over", "layer")
    assert [sign for _r, sign in log[-1][3].terms] == [-1]


def test_a_far_partner_leaves_no_term(recorded, monkeypatch):
    log, _state = recorded
    monkeypatch.setattr(_cppparted, "_PARTED_MIN", 0)
    mine, theirs = operand_regions("far", False)
    _cppparted.parted_union("layer", "or", mine, theirs)
    assert log[-1][3].terms == []


class Duck:
    """A region stand-in that logs every question it is asked."""

    def __init__(self, name, log, count, empty=False, rectilinear=True, near=(), exportable=True, boom=None):
        self.name, self.log, self._count, self.empty = name, log, count, empty
        self.rect, self.near, self.export, self.boom = rectilinear, near, exportable, boom

    def is_empty(self):
        self.log.append((self.name, "empty"))
        return self.empty

    def count(self):
        self.log.append((self.name, "count"))
        return self._count

    def is_rectilinear(self):
        self.log.append((self.name, "rectilinear"))
        return self.rect

    def rows_near(self, other):
        self.log.append((self.name, "rows_near", other.name))
        return np.array(self.near, dtype=np.int64)

    def select(self, rows):
        self.log.append((self.name, "select", rows.tolist()))
        return Duck(self.name + "'", self.log, len(rows))

    def boolean_split(self, near, op):
        self.log.append((self.name, "split", near.name, op))
        if self.boom:
            raise RuntimeError(self.boom)
        return Duck("pieces", self.log, 1, empty=self.name == "never"), None

    def exportable(self):
        self.log.append((self.name, "exportable"))
        return self.export


DUCKS = [
    {},
    {"a": {"empty": True}},
    {"b": {"empty": True}},
    {"a": {"rectilinear": False}},
    {"b": {"rectilinear": False}},
    {"a": {"near": (0, 1, 2, 3, 4)}},
    {"a": {"near": (1,)}, "b": {"exportable": False}},
    {"a": {"near": (1,), "exportable": False}},
    {"a": {"near": (1,)}, "b": {"boom": "split failed"}},
    {"a": {"near": (1, 2)}, "b": {"count": 2}},
]


@pytest.mark.parametrize("spec", DUCKS, ids=lambda s: "-".join(f"{k}{sorted(v)}" for k, v in s.items()) or "plain")
@pytest.mark.parametrize("least", [None, 0, 4, 5])
@pytest.mark.parametrize("share", [0.25, 0.5, 1])
def test_stand_in_operands_are_asked_in_the_stored_order(spec, least, share, recorded, monkeypatch):
    log, state = recorded
    monkeypatch.setattr(_cppparted, "_PARTED_MIN", least)
    monkeypatch.setattr(_cppparted, "_NEAR_SHARE", share)
    runs = []
    for fn in (_cppparted.parted_union, ref_parted_union):
        log.clear()
        calls = []
        a = Duck("a", calls, **{"count": 8, **spec.get("a", {})})
        b = Duck("b", calls, **{"count": 4, **spec.get("b", {})})
        answer = outcome(fn, "layer", "or", a, b)
        runs.append((answer[0] if answer[0] != "value" else "value", str(answer[1]) if answer[0] != "value" else answer[1],
                     calls, [entry[0] for entry in log]))
    assert runs[0] == runs[1]


# What a union kept as parts reads, against the union itself.

@pytest.mark.parametrize("case", ["one_near", "half_near", "inside", "ring_and_box", "abut", "far"])
def test_the_readings_are_the_unions(case):
    mine, theirs = operand_regions(case, False)
    pieces, merged = mine.boolean_split(theirs, "or")
    union = pieces if merged is None else merged
    near = mine.select(mine.rows_near(theirs))
    pieces, merged = theirs.boolean_split(near, "and")
    overlap = pieces if merged is None else merged
    parts = _cppparted._PartedRegion(mine, theirs, [] if overlap.is_empty() else [(overlap, -1)])
    assert parts.exact_area() == union.exact_area()
    assert parts.bbox() == tuple(union.bbox())
    grid_window = ((-5, -5), (9, 9), (30, 30), (25, 25))
    np.testing.assert_array_equal(parts.window_areas(*grid_window), union.window_areas(*grid_window), strict=True)


# The join of two operands' rows.

class Rows:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def join_consumed(self, other):
        self.log.append(("consumed", self.name, other.name))
        return "consumed"

    def boolean(self, other, word):
        self.log.append(("boolean", self.name, other.name, word))
        return "joined"


class Operand:
    def __init__(self, name, hollow, log, fault=None):
        self.name, self.hollow, self.log, self.fault = name, hollow, log, fault

    def _cpp_hollow(self):
        self.log.append((self.name, "hollow"))
        if self.fault == "hollow":
            raise RuntimeError("hollow")
        return self.hollow

    def _cpp_rows_region(self):
        self.log.append((self.name, "rows"))
        if self.fault == "rows":
            raise NotImplementedError("rows")
        return Rows(self.name, self.log)


def ref_rows_joined(layer, theirs):
    """The 67173255 ``_rows_joined`` body."""
    mine_made, theirs_made = not layer._cpp_hollow(), not theirs._cpp_hollow()
    mine, other = layer._cpp_rows_region(), theirs._cpp_rows_region()
    if mine_made and theirs_made:
        return mine.join_consumed(other)
    return mine.boolean(other, "join")


@pytest.mark.parametrize("faults", [(None, None), ("hollow", None), (None, "hollow"), ("rows", None),
                                    (None, "rows"), ("rows", "hollow"), ("hollow", "rows")])
@pytest.mark.parametrize("hollow", list(itertools.product([False, True], repeat=2)))
def test_the_joined_rows_are_consumed_only_when_both_are_made(hollow, faults):
    runs = []
    for fn in (_rows_joined, ref_rows_joined):
        log = []
        a, b = Operand("a", hollow[0], log, faults[0]), Operand("b", hollow[1], log, faults[1])
        answer = outcome(fn, a, b)
        runs.append((answer, log))
    assert runs[0] == runs[1]
    if faults == (None, None):
        assert runs[0][0] == ("value", "consumed" if not any(hollow) else "joined")
