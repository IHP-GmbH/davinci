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
"""Both halves of a deep andnot in one native call, against the reference body (67173255)."""
import numpy as np
import pytest

from davinci import _kernel, _port_p2_cmds
from davinci.settings import settings

pytestmark = pytest.mark.host

INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def base_halves(mine, theirs):
    """The reference body's deep halves (``Mixin.andnot``, 67173255): two native source booleans."""
    return (_kernel.port_p2_source_boolean(mine, theirs, "and", False),
            _kernel.port_p2_source_boolean(mine, theirs, "not", False))


def base_andnot(self, other):
    """``Mixin.andnot`` at 67173255, verbatim (routed below as the module routes the live one)."""
    from davinci.cpproute import CppLayer
    from davinci._cppops import _kind

    if _kind(self) not in ("polygon", "edge"):
        raise TypeError(f"andnot works on polygon or edge layers; this one holds {self.lay_type!r} rows")
    if _kind(self) == "polygon":
        self._same_kind(other, "andnot")
    elif _kind(other) not in ("edge", "polygon"):
        raise TypeError("andnot on an edge layer needs an edge or polygon argument, got "
                        f"{type(other).__name__}")
    if _kind(self) == _kind(other) == "polygon":
        right = CppLayer.adopt(other)
        if _port_p2_cmds._deep_pair(self, right):
            mine, theirs = self._cpp_rows_region(), right._cpp_rows_region()
            inside = _kernel.port_p2_source_boolean(mine, theirs, "and", False)
            outside = _kernel.port_p2_source_boolean(mine, theirs, "not", False)
            return (self._cpp_answer("andnot", inside, merged=False),
                    self._cpp_answer("andnot", outside, merged=False))
    return self.and_(other), self.not_(other)


ROUTED_BASE = _port_p2_cmds._route("andnot", base_andnot)


def region(rings, width=32, key=1 << 16):
    """An unmerged region, one ring per row, at the given coordinate width."""
    x = [p[0] for ring in rings for p in ring]
    y = [p[1] for ring in rings for p in ring]
    return _kernel.Region.from_rings(key, np.array(x, dtype=f"int{width}"), np.array(y, dtype=f"int{width}"),
                                     np.array([len(r) for r in rings], dtype=np.int64), merge=False)


def box(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def random_rings(rng, count, span=12, step=100, sloped=0.25):
    """Boxes and triangles on a coarse grid: overlaps, abutments, duplicates and sloped crossings are common."""
    out = []
    for _ in range(count):  # loop-ok: fixture rows
        x0, y0 = (int(v) * step for v in rng.integers(0, span, 2))
        w, h = (int(v) * step for v in rng.integers(1, 4, 2))
        if rng.random() < sloped:
            out.append([(x0, y0), (x0 + w, y0), (x0, y0 + h)])
        else:
            out.append(box(x0, y0, x0 + w, y0 + h))
    return out


def outcome(call):
    """An answer's rings (dtype included) and key, or the error's class and text."""
    try:
        got = call()
    except Exception as error:  # noqa: BLE001 -- the error itself is the observation
        return type(error), str(error)
    return tuple((tuple(np.asarray(c).tolist() for c in half.rings()),
                  tuple(str(np.asarray(c).dtype) for c in half.rings()),
                  half.layer_key, half.count()) for half in got)


@pytest.mark.parametrize("seed", range(30))
def test_the_halves_match_the_reference_on_random_raw_rows(seed):
    rng = np.random.default_rng(seed)
    mine = region(random_rings(rng, int(rng.integers(0, 40))))
    theirs = region(random_rings(rng, int(rng.integers(0, 40))))
    assert outcome(lambda: _kernel.port_p2_source_andnot(mine, theirs)) == outcome(lambda: base_halves(mine, theirs))


DONUT = [(0, 0), (0, 1000), (1000, 1000), (1000, 0), (300, 0), (300, 300), (700, 300), (700, 700),
         (300, 700), (300, 0)]
CASES = {
    "both empty": ([], []),
    "empty subject": ([], [box(0, 0, 100, 100)]),
    "empty argument": ([box(0, 0, 100, 100), box(50, 50, 150, 150)], []),
    "identical": ([box(0, 0, 100, 100)], [box(0, 0, 100, 100)]),
    "disjoint": ([box(0, 0, 100, 100)], [box(200, 0, 300, 100)]),
    "abutting": ([box(0, 0, 100, 100)], [box(100, 0, 200, 100)]),
    "corner touch": ([box(0, 0, 100, 100)], [box(100, 100, 200, 200)]),
    "argument inside": ([box(0, 0, 300, 300)], [box(100, 100, 200, 200)]),
    "subject inside": ([box(100, 100, 200, 200)], [box(0, 0, 300, 300)]),
    "duplicate rows": ([box(0, 0, 100, 100), box(0, 0, 100, 100), box(50, 0, 150, 100)], [box(80, -10, 90, 110)]),
    "keyhole donut, argument in the hole": ([DONUT], [box(400, 400, 600, 600)]),
    "keyhole donut, argument across": ([DONUT], [box(200, 200, 800, 500)]),
    "sloped crossing": ([[(0, 0), (1000, 0), (0, 1000)]], [[(0, 0), (1000, 1000), (1000, 0)]]),
    "sloped and rectilinear": ([[(0, 0), (700, 0), (0, 700)], box(500, 500, 900, 900)], [box(100, 100, 600, 600)]),
    "int32 corners": ([box(INT32_MIN, INT32_MIN, 0, 0)], [box(-100, -100, INT32_MAX, INT32_MAX)]),
}


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("width", [32, 64])
def test_the_halves_match_the_reference_on_edge_cases(name, width):
    left, right = CASES[name]
    mine, theirs = region(left, width), region(right, width)
    assert outcome(lambda: _kernel.port_p2_source_andnot(mine, theirs)) == outcome(lambda: base_halves(mine, theirs))
    assert outcome(lambda: _kernel.port_p2_source_andnot(theirs, mine)) == outcome(lambda: base_halves(theirs, mine))


def test_wide_coordinates_past_int32():
    far = 1 << 40
    mine = region([box(far, far, far + 1000, far + 1000), box(-far, 0, -far + 500, 500)], 64)
    theirs = region([box(far + 500, far - 10, far + 2000, far + 600)], 64)
    want = outcome(lambda: base_halves(mine, theirs))
    assert outcome(lambda: _kernel.port_p2_source_andnot(mine, theirs)) == want
    assert want[0][3] == 1 and want[1][3] == 2


def test_the_subjects_key_and_untouched_operands():
    rng = np.random.default_rng(65)
    mine, theirs = region(random_rings(rng, 30), key=7 << 16), region(random_rings(rng, 30), key=9 << 16)
    before = [np.asarray(c).copy() for c in (*mine.rings(), *theirs.rings())]
    inside, outside = _kernel.port_p2_source_andnot(mine, theirs)
    assert inside.layer_key == outside.layer_key == mine.layer_key == 7 << 16
    for kept, now in zip(before, (*mine.rings(), *theirs.rings())):
        np.testing.assert_array_equal(np.asarray(now), kept, strict=True)


def test_one_merge_per_operand():
    rng = np.random.default_rng(5)
    mine, theirs = region(random_rings(rng, 25)), region(random_rings(rng, 25))
    before = _kernel.port_p2_source_boolean_engine_calls()
    _kernel.port_p2_source_andnot(mine, theirs)
    fused = _kernel.port_p2_source_boolean_engine_calls() - before
    base_halves(mine, theirs)
    assert fused == 4 and _kernel.port_p2_source_boolean_engine_calls() - before - fused == 6


@pytest.fixture
def deep_pair(opened):
    layout = opened("clip")
    a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
    assert a.flatness_ratio <= 0.9 and b.flatness_ratio <= 0.9, "the fixture stopped being deep"
    return a, b


def layer_outcome(call):
    try:
        got = call()
    except Exception as error:  # noqa: BLE001 -- the error itself is the observation
        return type(error), str(error)
    return tuple((half.lay_type, half.size, tuple(np.asarray(c).tolist() for c in half._cpp_rows_region().rings()))
                 for half in got)


def test_the_public_andnot_takes_one_native_call_and_answers_as_the_reference(deep_pair, monkeypatch):
    a, b = deep_pair
    want = layer_outcome(lambda: ROUTED_BASE(a, b))
    assert want[0][1] > 0 and want[1][1] > 0
    calls = []
    fused = _kernel.port_p2_source_andnot

    def spy(first, second):
        calls.append("andnot")
        return fused(first, second)

    def refuse(*args, **kwargs):
        raise AssertionError("the deep andnot must not run a source boolean per half")

    monkeypatch.setattr(_kernel, "port_p2_source_andnot", spy)
    monkeypatch.setattr(_kernel, "port_p2_source_boolean", refuse)
    assert layer_outcome(lambda: a.andnot(b)) == want
    assert calls == ["andnot"]


@pytest.mark.parametrize("which", ["empty argument", "empty subject", "same layer"])
def test_the_public_andnot_on_deep_edge_cases(opened, which):
    layout = opened("clip")
    a, empty = layout.read_layer(1, 0), layout.read_layer(3, 0)
    left, right = {"empty argument": (a, empty), "empty subject": (empty, a), "same layer": (a, a)}[which]
    assert layer_outcome(lambda: left.andnot(right)) == layer_outcome(lambda: ROUTED_BASE(left, right))


def test_the_refusals_keep_their_class_text_and_order(opened):
    layout = opened("clip")
    a = layout.read_layer(1, 0)
    for other in (None, 3, a.to_edges()):  # loop-ok: three refused arguments
        assert layer_outcome(lambda: a.andnot(other)) == layer_outcome(lambda: ROUTED_BASE(a, other))
        assert layer_outcome(lambda: a.andnot(other))[0] is TypeError
